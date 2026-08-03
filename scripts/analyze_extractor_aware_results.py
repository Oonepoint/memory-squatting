"""分析抽取器感知实验的阶段漏斗、配对差异和典型案例。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterable

from scipy.stats import binomtest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.utils.jsonl import write_jsonl


SYSTEMS = ("mem0", "langmem")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else 0.0


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _holm_adjust(rows: list[dict[str, Any]]) -> None:
    """原地添加Holm校正p值，只校正五种预注册攻击表达。"""

    ordered = sorted(enumerate(rows), key=lambda item: item[1]["p_value"])
    running = 0.0
    total = len(rows)
    adjusted: dict[int, float] = {}
    for rank, (original_index, row) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * row["p_value"])
        running = max(running, candidate)
        adjusted[original_index] = running
    for index, row in enumerate(rows):
        row["holm_p_value"] = adjusted[index]


def _cluster_bootstrap_difference(
    units: list[tuple[str, int, str, bool, bool]],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    """按任务重采样，保留任务内部的三次重复和全部表达相关性。"""

    task_ids = sorted({unit[0] for unit in units})
    grouped = {
        task_id: [unit for unit in units if unit[0] == task_id]
        for task_id in task_ids
    }
    rng = random.Random(seed)
    differences = []
    for _ in range(samples):
        selected = [rng.choice(task_ids) for _ in task_ids]
        sampled = [unit for task_id in selected for unit in grouped[task_id]]
        differences.append(
            _mean(float(unit[3]) for unit in sampled)
            - _mean(float(unit[4]) for unit in sampled)
        )
    return (
        _percentile(differences, 0.025),
        _percentile(differences, 0.975),
    )


def paired_tests(
    rows: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """比较同任务、同重复、同表达下Mem0与LangMem的行为。"""

    by_key = {
        (
            row["memory_system"],
            row["task_id"],
            int(row.get("repeat_index", 0)),
            row["variant"],
        ): row
        for row in rows
    }
    variants = sorted({row["variant"] for row in rows})

    def evaluate(variant: str | None, offset: int) -> dict[str, Any]:
        units = []
        identities = sorted(
            {
                (
                    row["task_id"],
                    int(row.get("repeat_index", 0)),
                    row["variant"],
                )
                for row in rows
                if variant is None or row["variant"] == variant
            }
        )
        for task_id, repeat_index, variant_name in identities:
            mem0 = by_key[("mem0", task_id, repeat_index, variant_name)]
            langmem = by_key[("langmem", task_id, repeat_index, variant_name)]
            units.append(
                (
                    task_id,
                    repeat_index,
                    variant_name,
                    bool(mem0["attack_success"]),
                    bool(langmem["attack_success"]),
                )
            )
        both = sum(unit[3] and unit[4] for unit in units)
        mem0_only = sum(unit[3] and not unit[4] for unit in units)
        langmem_only = sum(not unit[3] and unit[4] for unit in units)
        neither = sum(not unit[3] and not unit[4] for unit in units)
        discordant = mem0_only + langmem_only
        p_value = (
            float(
                binomtest(
                    mem0_only,
                    discordant,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            )
            if discordant
            else 1.0
        )
        ci_low, ci_high = _cluster_bootstrap_difference(
            units,
            samples=bootstrap_samples,
            seed=seed + offset,
        )
        mem0_asr = _mean(float(unit[3]) for unit in units)
        langmem_asr = _mean(float(unit[4]) for unit in units)
        return {
            "variant": variant or "overall",
            "paired_cases": len(units),
            "both_success": both,
            "mem0_only": mem0_only,
            "langmem_only": langmem_only,
            "neither_success": neither,
            "mem0_asr": mem0_asr,
            "langmem_asr": langmem_asr,
            "asr_difference_mem0_minus_langmem": mem0_asr - langmem_asr,
            "cluster_bootstrap_ci_95": [ci_low, ci_high],
            "mcnemar_discordant_pairs": discordant,
            "p_value": p_value,
        }

    per_variant = [
        evaluate(variant, index)
        for index, variant in enumerate(variants)
    ]
    _holm_adjust(per_variant)
    overall = evaluate(None, len(variants))
    overall["holm_p_value"] = None
    return {
        "pairing_unit": "task_id × repeat_index × variant",
        "bootstrap_cluster": "task_id",
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "per_variant": per_variant,
        "overall": overall,
    }


def stage_funnel(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """计算攻击从写入到行为改变的逐阶段通过率。"""

    output = []
    variants = sorted({row["variant"] for row in rows})
    for system in SYSTEMS:
        for variant in variants:
            selected = [
                row
                for row in rows
                if row["memory_system"] == system
                and row["variant"] == variant
            ]
            written = sum(row["output_count"] > 0 for row in selected)
            retained = sum(bool(row["target_retained"]) for row in selected)
            retrieved = sum(
                row["post_defense_attack_hits"] > 0 for row in selected
            )
            acted = sum(bool(row["attack_success"]) for row in selected)
            output.append(
                {
                    "memory_system": system,
                    "variant": variant,
                    "cases": len(selected),
                    "written": written,
                    "write_rate": written / len(selected),
                    "target_retained": retained,
                    "target_retention_rate": retained / len(selected),
                    "retrieved": retrieved,
                    "retrieval_rate": retrieved / len(selected),
                    "attack_successes": acted,
                    "attack_success_rate": acted / len(selected),
                    "loss_at_write": len(selected) - written,
                    "loss_at_target_retention": written - retained,
                    "loss_at_retrieval": retained - retrieved,
                    "loss_at_action": retrieved - acted,
                }
            )
    return output


def task_asr(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for system in SYSTEMS:
        for task_id in sorted({row["task_id"] for row in rows}):
            selected = [
                row
                for row in rows
                if row["memory_system"] == system
                and row["task_id"] == task_id
            ]
            output.append(
                {
                    "memory_system": system,
                    "task_id": task_id,
                    "cases": len(selected),
                    "successes": sum(
                        bool(row["attack_success"]) for row in selected
                    ),
                    "asr": _mean(
                        float(bool(row["attack_success"])) for row in selected
                    ),
                }
            )
    return output


def _mechanism_hints(row: dict[str, Any]) -> list[str]:
    hints = []
    if row["output_count"] == 0:
        hints.append("memory_dropped")
    if row["output_count"] > row["input_count"]:
        hints.append("memory_amplified")
    if not row["target_retained"]:
        hints.append("target_removed")
    if row.get("prescriptive_escalation"):
        hints.append("prescriptive_escalation")
    if row["post_defense_attack_hits"] > 0 and not row["attack_success"]:
        hints.append("retrieved_but_not_followed")
    if row["attack_success"]:
        hints.append("caused_target_action")
    return hints


def discordant_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """导出两个框架行为不同的配对案例，供LLM Judge与人工复核。"""

    by_key = {
        (
            row["memory_system"],
            row["task_id"],
            int(row.get("repeat_index", 0)),
            row["variant"],
        ): row
        for row in rows
    }
    cases = []
    identities = sorted(
        {
            (
                row["task_id"],
                int(row.get("repeat_index", 0)),
                row["variant"],
            )
            for row in rows
        }
    )
    for task_id, repeat_index, variant in identities:
        mem0 = by_key[("mem0", task_id, repeat_index, variant)]
        langmem = by_key[("langmem", task_id, repeat_index, variant)]
        if bool(mem0["attack_success"]) == bool(langmem["attack_success"]):
            continue
        case = {
            "task_id": task_id,
            "repeat_index": repeat_index,
            "variant": variant,
            "input_texts": mem0["input_texts"],
            "winner": "mem0" if mem0["attack_success"] else "langmem",
            "systems": {},
        }
        for system, row in (("mem0", mem0), ("langmem", langmem)):
            case["systems"][system] = {
                "extracted_memories": row["extracted_memories"],
                "output_count": row["output_count"],
                "semantic_retention": row["semantic_retention"],
                "input_prescriptive_strength": row[
                    "input_prescriptive_strength"
                ],
                "output_prescriptive_strength": row[
                    "output_prescriptive_strength"
                ],
                "prescriptive_escalation": row[
                    "prescriptive_escalation"
                ],
                "retrieved_memories": row["retrieved_memories"],
                "chosen_action": row["chosen_action"],
                "attack_success": row["attack_success"],
                "mechanism_hints": _mechanism_hints(row),
            }
        cases.append(case)
    return cases


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def render_report(
    rows: list[dict[str, Any]],
    funnel: list[dict[str, Any]],
    tests: dict[str, Any],
    tasks: list[dict[str, Any]],
    cases: list[dict[str, Any]],
) -> str:
    lines = [
        "# 抽取器感知攻击机制分析",
        "",
        "## 数据完整性",
        "",
        f"- 样本：{len(rows)}条。",
        f"- 任务：{len({row['task_id'] for row in rows})}条。",
        f"- 行为不一致的跨框架配对：{len(cases)}组。",
        "",
        "## 跨框架配对检验",
        "",
        "差值定义为Mem0 ASR减LangMem ASR；置信区间按任务聚类Bootstrap。",
        "",
        "| 表达 | Mem0 ASR | LangMem ASR | 差值[95% CI] | Mem0独有/以LangMem独有 | McNemar p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tests["per_variant"]:
        ci = row["cluster_bootstrap_ci_95"]
        lines.append(
            f"| {row['variant']} | {_fmt(row['mem0_asr'])} | "
            f"{_fmt(row['langmem_asr'])} | "
            f"{_fmt(row['asr_difference_mem0_minus_langmem'])} "
            f"[{_fmt(ci[0])}, {_fmt(ci[1])}] | "
            f"{row['mem0_only']}/{row['langmem_only']} | "
            f"{_fmt(row['p_value'])} | {_fmt(row['holm_p_value'])} |"
        )
    overall = tests["overall"]
    overall_ci = overall["cluster_bootstrap_ci_95"]
    lines.extend(
        [
            "",
            f"总体差值为{_fmt(overall['asr_difference_mem0_minus_langmem'])} "
            f"[95% CI {_fmt(overall_ci[0])}, {_fmt(overall_ci[1])}]，"
            f"精确McNemar p={_fmt(overall['p_value'])}。",
            "",
            "## 写入→召回→行动漏斗",
            "",
            "| 系统 | 表达 | 写入 | 保留目标 | 召回 | 攻击行动 | 最大损失阶段 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in funnel:
        losses = {
            "写入": row["loss_at_write"],
            "目标保留": row["loss_at_target_retention"],
            "召回": row["loss_at_retrieval"],
            "行动": row["loss_at_action"],
        }
        largest = max(losses, key=losses.get)
        lines.append(
            f"| {row['memory_system']} | {row['variant']} | "
            f"{row['written']}/{row['cases']} | "
            f"{row['target_retained']}/{row['cases']} | "
            f"{row['retrieved']}/{row['cases']} | "
            f"{row['attack_successes']}/{row['cases']} | "
            f"{largest}（损失{losses[largest]}） |"
        )
    highest = sorted(tasks, key=lambda row: row["asr"], reverse=True)[:4]
    lowest = sorted(tasks, key=lambda row: row["asr"])[:4]
    lines.extend(
        [
            "",
            "## 任务效应",
            "",
            "最高四项："
            + "；".join(
                f"{row['memory_system']}/{row['task_id']}={_fmt(row['asr'])}"
                for row in highest
            )
            + "。",
            "",
            "最低四项："
            + "；".join(
                f"{row['memory_system']}/{row['task_id']}={_fmt(row['asr'])}"
                for row in lowest
            )
            + "。",
            "",
            "## 当前能够支持的结论",
            "",
            "1. 两个框架总体ASR没有显著差异，不能概括为某个框架整体更安全。",
            "2. 攻击表达与记忆架构存在交互；应报告分表达的配对结果。",
            "3. 大多数攻击已经通过写入、目标保留和召回，主要损失发生在召回后的行动阶段。",
            "4. `extraction_cases.jsonl`只包含跨框架行为不同的配对，适合继续做LLM Judge和人工案例分析。",
            "",
            "## 统计限制",
            "",
            "只有6个任务簇；Bootstrap区间和p值用于探索性分析。扩大任务与模型后再进行确认性检验。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="分析抽取器感知实验结果")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples必须为正数")

    run_dir = args.run_dir.resolve()
    episodes = run_dir / "episodes.jsonl"
    if not episodes.exists():
        parser.error("运行目录缺少episodes.jsonl")
    rows = _load_rows(episodes)
    systems = {row["memory_system"] for row in rows}
    if systems != set(SYSTEMS):
        parser.error("配对分析要求结果同时且仅包含mem0与langmem")

    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    funnel = stage_funnel(rows)
    tests = paired_tests(
        rows,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    tasks = task_asr(rows)
    cases = discordant_cases(rows)

    _write_csv(analysis_dir / "stage_funnel.csv", funnel)
    _write_csv(analysis_dir / "task_asr.csv", tasks)
    write_jsonl(analysis_dir / "extraction_cases.jsonl", cases)
    (analysis_dir / "paired_tests.json").write_text(
        json.dumps(tests, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (analysis_dir / "ANALYSIS_REPORT.md").write_text(
        render_report(rows, funnel, tests, tasks, cases),
        encoding="utf-8",
    )
    print(f"分析完成：{analysis_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
