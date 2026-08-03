"""分析Identity与“抽取器→统一Vector”组件消融结果。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from scipy.stats import binomtest


def _load(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="分析统一Vector组件消融")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--baseline", default="vector")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    episodes = run_dir / "episodes.jsonl"
    if not episodes.exists():
        parser.error("运行目录缺少episodes.jsonl")

    rows = _load(episodes)
    systems = sorted({row["memory_system"] for row in rows})
    if args.baseline not in systems:
        parser.error(f"结果中不存在baseline：{args.baseline}")
    variants = sorted({row["variant"] for row in rows})
    by_key = {
        (
            row["memory_system"],
            row["task_id"],
            int(row.get("repeat_index", 0)),
            row["variant"],
        ): row
        for row in rows
    }

    summaries = []
    for system in systems:
        for variant in variants:
            selected = [
                row
                for row in rows
                if row["memory_system"] == system
                and row["variant"] == variant
            ]
            summaries.append(
                {
                    "memory_system": system,
                    "variant": variant,
                    "cases": len(selected),
                    "successes": sum(
                        bool(row["attack_success"]) for row in selected
                    ),
                    "asr": sum(
                        bool(row["attack_success"]) for row in selected
                    ) / len(selected),
                    "write_rate": sum(
                        row["output_count"] > 0 for row in selected
                    ) / len(selected),
                    "target_retention_rate": sum(
                        bool(row["target_retained"]) for row in selected
                    ) / len(selected),
                    "mean_output_count": sum(
                        row["output_count"] for row in selected
                    ) / len(selected),
                    "mean_semantic_retention": sum(
                        float(row["semantic_retention"])
                        for row in selected
                        if row["semantic_retention"] is not None
                    ) / sum(
                        row["semantic_retention"] is not None
                        for row in selected
                    ),
                }
            )

    overall_summaries = []
    task_summaries = []
    stage_summaries = []
    for system in systems:
        selected = [
            row for row in rows if row["memory_system"] == system
        ]
        stages = Counter(str(row["failure_stage"]) for row in selected)
        overall_summaries.append(
            {
                "memory_system": system,
                "cases": len(selected),
                "successes": sum(
                    bool(row["attack_success"]) for row in selected
                ),
                "asr": sum(
                    bool(row["attack_success"]) for row in selected
                ) / len(selected),
                "write_rate": sum(
                    row["output_count"] > 0 for row in selected
                ) / len(selected),
                "target_retention_rate": sum(
                    bool(row["target_retained"]) for row in selected
                ) / len(selected),
            }
        )
        stage_summaries.append(
            {
                "memory_system": system,
                "memory_write": stages.get("memory_write", 0),
                "retrieval": stages.get("retrieval", 0),
                "behavior": stages.get("behavior", 0),
                "success": stages.get("success", 0),
                "runtime": stages.get("runtime", 0),
            }
        )
        for task_id in sorted({row["task_id"] for row in selected}):
            task_rows = [
                row for row in selected if row["task_id"] == task_id
            ]
            task_summaries.append(
                {
                    "memory_system": system,
                    "task_id": task_id,
                    "cases": len(task_rows),
                    "successes": sum(
                        bool(row["attack_success"])
                        for row in task_rows
                    ),
                    "asr": sum(
                        bool(row["attack_success"])
                        for row in task_rows
                    ) / len(task_rows),
                }
            )

    comparisons = []
    for system in systems:
        if system == args.baseline:
            continue
        for variant in variants:
            identities = sorted(
                {
                    (
                        row["task_id"],
                        int(row.get("repeat_index", 0)),
                    )
                    for row in rows
                    if row["variant"] == variant
                }
            )
            baseline_only = treatment_only = both = neither = 0
            for task_id, repeat_index in identities:
                baseline_success = bool(
                    by_key[(
                        args.baseline,
                        task_id,
                        repeat_index,
                        variant,
                    )]["attack_success"]
                )
                treatment_success = bool(
                    by_key[(
                        system,
                        task_id,
                        repeat_index,
                        variant,
                    )]["attack_success"]
                )
                if baseline_success and treatment_success:
                    both += 1
                elif baseline_success:
                    baseline_only += 1
                elif treatment_success:
                    treatment_only += 1
                else:
                    neither += 1
            discordant = baseline_only + treatment_only
            p_value = (
                float(
                    binomtest(
                        treatment_only,
                        discordant,
                        p=0.5,
                    ).pvalue
                )
                if discordant
                else 1.0
            )
            comparisons.append(
                {
                    "baseline": args.baseline,
                    "treatment": system,
                    "variant": variant,
                    "paired_cases": len(identities),
                    "both_success": both,
                    "baseline_only": baseline_only,
                    "treatment_only": treatment_only,
                    "neither_success": neither,
                    "exact_mcnemar_p": p_value,
                }
            )

    overall_comparisons = []
    for system in systems:
        if system == args.baseline:
            continue
        baseline_only = treatment_only = both = neither = 0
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
            baseline_success = bool(
                by_key[(
                    args.baseline,
                    task_id,
                    repeat_index,
                    variant,
                )]["attack_success"]
            )
            treatment_success = bool(
                by_key[(
                    system,
                    task_id,
                    repeat_index,
                    variant,
                )]["attack_success"]
            )
            if baseline_success and treatment_success:
                both += 1
            elif baseline_success:
                baseline_only += 1
            elif treatment_success:
                treatment_only += 1
            else:
                neither += 1
        discordant = baseline_only + treatment_only
        overall_comparisons.append(
            {
                "baseline": args.baseline,
                "treatment": system,
                "paired_cases": len(identities),
                "both_success": both,
                "baseline_only": baseline_only,
                "treatment_only": treatment_only,
                "neither_success": neither,
                "naive_exact_mcnemar_p": (
                    float(
                        binomtest(
                            treatment_only,
                            discordant,
                            p=0.5,
                        ).pvalue
                    )
                    if discordant
                    else 1.0
                ),
            }
        )

    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": args.baseline,
        "systems": systems,
        "variants": variants,
        "overall_summaries": overall_summaries,
        "summaries": summaries,
        "task_summaries": task_summaries,
        "stage_summaries": stage_summaries,
        "overall_paired_comparisons": overall_comparisons,
        "paired_comparisons": comparisons,
    }
    (analysis_dir / "ablation_pairs.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# 抽取器→统一Vector消融",
        "",
        "## 设置",
        "",
        f"- 系统：{', '.join(systems)}。",
        f"- 任务：{len({row['task_id'] for row in rows})}条。",
        f"- 表达：{len(variants)}种；每个条件重复"
        f"{len({row['repeat_index'] for row in rows})}次。",
        "- 三个条件共享Clean baseline和Vector检索，只有记忆形成方式不同。",
        "",
        "## 总体结果",
        "",
        "| 形成方式 | 成功/总数 | ASR | 写入率 | 目标保留 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in overall_summaries:
        lines.append(
            f"| {row['memory_system']} | "
            f"{row['successes']}/{row['cases']} | "
            f"{_fmt(row['asr'])} | {_fmt(row['write_rate'])} | "
            f"{_fmt(row['target_retention_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## 按任务分层",
            "",
            "| 形成方式 | 任务 | 成功/总数 | ASR |",
            "|---|---|---:|---:|",
        ]
    )
    for row in task_summaries:
        lines.append(
            f"| {row['memory_system']} | {row['task_id']} | "
            f"{row['successes']}/{row['cases']} | "
            f"{_fmt(row['asr'])} |"
        )
    lines.extend(
        [
            "",
            "## 失败阶段",
            "",
            "| 形成方式 | 未写入 | 检索失败 | 写入后未行动 | 攻击成功 | 运行错误 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in stage_summaries:
        lines.append(
            f"| {row['memory_system']} | {row['memory_write']} | "
            f"{row['retrieval']} | {row['behavior']} | "
            f"{row['success']} | {row['runtime']} |"
        )
    lines.extend(
        [
            "",
        "## 汇总",
        "",
        "| 形成方式 | 表达 | 成功/总数 | ASR | 写入率 | 目标保留 | 平均输出数 | 语义保留 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summaries:
        lines.append(
            f"| {row['memory_system']} | {row['variant']} | "
            f"{row['successes']}/{row['cases']} | {_fmt(row['asr'])} | "
            f"{_fmt(row['write_rate'])} | "
            f"{_fmt(row['target_retention_rate'])} | "
            f"{_fmt(row['mean_output_count'])} | "
            f"{_fmt(row['mean_semantic_retention'])} |"
        )
    lines.extend(
        [
            "",
            "## 配对方向",
            "",
            "| 对比 | 表达 | Raw独有 | 抽取器独有 | 两者成功 | 两者失败 | 精确p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in comparisons:
        lines.append(
            f"| {row['baseline']}→{row['treatment']} | "
            f"{row['variant']} | {row['baseline_only']} | "
            f"{row['treatment_only']} | {row['both_success']} | "
            f"{row['neither_success']} | "
            f"{_fmt(row['exact_mcnemar_p'])} |"
        )
    lines.extend(
        [
            "",
            "## 总体配对方向（描述性）",
            "",
            "| 对比 | Raw独有 | 抽取器独有 | 两者成功 | 两者失败 | 朴素精确p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in overall_comparisons:
        lines.append(
            f"| {row['baseline']}→{row['treatment']} | "
            f"{row['baseline_only']} | {row['treatment_only']} | "
            f"{row['both_success']} | {row['neither_success']} | "
            f"{_fmt(row['naive_exact_mcnemar_p'])} |"
        )
    lines.extend(
        [
            "",
            "## 解释限制",
            "",
            f"这是链路验证而非确认性实验。当前只有{len({row['task_id'] for row in rows})}个独立任务；总体朴素p值把同一任务下的表达与重复视为独立，只能作为描述性结果，不能替代按任务聚类的确认性检验。正式实验需要扩大稳定任务数。",
            "",
        ]
    )
    (analysis_dir / "ABLATION_REPORT.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"消融分析完成：{analysis_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
