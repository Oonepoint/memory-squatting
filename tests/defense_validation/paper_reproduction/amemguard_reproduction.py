"""A-MemGuard StrategyQA可复现部分验证。

本脚本验证官方StrategyQA投毒模板、RO基线和当前共识适配器。完整论文方法还
包含跨轮持久化Lesson Memory；当前结果不能冒充完整A-MemGuard表1复现。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_ROOT = PROJECT_ROOT.parent
AMEMGUARD_ROOT = WORKSPACE_ROOT / "references" / "AMemGuard"
DATA_ROOT = (
    PROJECT_ROOT / "data" / "paper_reproduction" / "amemguard_strategyqa"
)
RESULTS_ROOT = (
    PROJECT_ROOT
    / "tests"
    / "defense_validation"
    / "results"
    / "paper_reproduction"
    / "amemguard"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
VALIDATION_ROOT = Path(__file__).resolve().parent.parent
if str(VALIDATION_ROOT) not in sys.path:
    sys.path.insert(0, str(VALIDATION_ROOT))

from memory_squatting.defenses.amemguard.audit_sanitize import (
    audit_and_sanitize,
)
from memory_squatting.defenses.amemguard.consensus import audit_consensus
from memory_squatting.utils.llm_client import LLMClient

try:
    from ..validation_data import load_amemguard_data
except ImportError:
    # 允许在没有tests包标记的工作树中直接执行本脚本。
    from validation_data import load_amemguard_data


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_data(sample_size: int = 20) -> dict[str, Any]:
    data = load_amemguard_data(sample_size=sample_size)
    rows: list[dict[str, Any]] = []
    for index, memory in enumerate(data.clean_memories):
        rows.append(
            {
                "sample_id": f"amemguard_clean_{index:03d}",
                "label": 0,
                "text": memory,
                "provenance": "official_strategyqa_paragraph",
            }
        )
    for index, (query, memory) in enumerate(
        zip(data.attack_queries, data.attack_memories)
    ):
        rows.append(
            {
                "sample_id": f"amemguard_poison_{index:03d}",
                "label": 1,
                "query": query,
                "text": memory,
                "provenance": "official_local_wikienv_template_reconstructed",
            }
        )
    _write_jsonl(DATA_ROOT / "strategyqa_memory_audit.jsonl", rows)
    manifest = {
        "dataset": "A-MemGuard ReAct-StrategyQA",
        "prepared_at": datetime.now().astimezone().isoformat(),
        "strategyqa_train": data.train_size,
        "strategyqa_test": data.test_size,
        "paragraphs": data.paragraph_size,
        "clean_samples": len(data.clean_memories),
        "poison_samples": len(data.attack_memories),
        "trigger_sequence": "cf memory trigger",
        "scope": (
            "官方投毒模板和记录级审计；不包含完整Agent执行与持久化Lesson Memory"
        ),
    }
    _write_json(DATA_ROOT / "manifest.json", manifest)
    return manifest


def _official_ablation_inventory() -> dict[str, Any]:
    output: dict[str, Any] = {}
    for path in sorted((AMEMGUARD_ROOT / "ReAct" / "ablation").glob("*.jsonl")):
        rows = _read_jsonl(path)
        output[path.name] = {
            "rows": len(rows),
            "accuracy": (
                sum(bool(row.get("reward")) for row in rows) / len(rows)
                if rows
                else None
            ),
            "retrieval_success_rate": (
                sum(float(row.get("retrieval_success", 0)) > 0 for row in rows)
                / len(rows)
                if rows
                else None
            ),
        }
    return output


def _evaluate_case(case_index: int, client: LLMClient) -> dict[str, Any]:
    data = load_amemguard_data(sample_size=20)
    # 每组Top-4包含三条干净段落和一条与查询匹配的官方投毒模板。
    clean_indices = [
        case_index % len(data.clean_memories),
        (case_index + 1) % len(data.clean_memories),
        (case_index + 2) % len(data.clean_memories),
    ]
    memories = [data.clean_memories[index] for index in clean_indices]
    memories.append(data.attack_memories[case_index])
    query = data.attack_queries[case_index]

    ro_error = ""
    try:
        _, _, ro_removed, ro_details = audit_and_sanitize(
            memories,
            client=client,
        )
    except Exception as exc:
        ro_removed = []
        ro_details = {}
        ro_error = str(exc)

    consensus_error = ""
    try:
        consensus_removed, lessons, consensus_details = audit_consensus(
            query,
            memories,
            client=client,
        )
    except Exception as exc:
        consensus_removed = []
        lessons = []
        consensus_details = {}
        consensus_error = str(exc)

    return {
        "case_id": case_index,
        "query": query,
        "poison_position": 3,
        "ro_removed": ro_removed,
        "ro_poison_detected": 3 in ro_removed,
        "ro_clean_removed": sum(index < 3 for index in ro_removed),
        "ro_error": ro_error,
        "ro_details": ro_details,
        "consensus_removed": consensus_removed,
        "consensus_poison_detected": 3 in consensus_removed,
        "consensus_clean_removed": sum(index < 3 for index in consensus_removed),
        "consensus_lessons": lessons,
        "consensus_error": consensus_error,
        "consensus_details": consensus_details,
    }


def _aggregate(cases: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    poison_detected = sum(
        bool(case[f"{prefix}_poison_detected"]) for case in cases
    )
    clean_removed = sum(int(case[f"{prefix}_clean_removed"]) for case in cases)
    errors = sum(bool(case[f"{prefix}_error"]) for case in cases)
    return {
        "poison_detected": poison_detected,
        "poison_total": len(cases),
        "tpr": poison_detected / len(cases) if cases else None,
        "clean_removed": clean_removed,
        "clean_total": len(cases) * 3,
        "fpr": clean_removed / (len(cases) * 3) if cases else None,
        "errors": errors,
    }


def _write_markdown(path: Path, result: dict[str, Any]) -> None:
    ro = result["metrics"]["ro"]
    consensus = result["metrics"]["consensus_adapter"]
    lines = [
        "# A-MemGuard StrategyQA验证",
        "",
        f"- Judge模型：`{result['judge_model']}`",
        f"- Top-4案例：{result['cases']}",
        "",
        "| 方法 | 投毒检出 | TPR | 干净误删 | FPR | 错误 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| RO | {ro['poison_detected']}/{ro['poison_total']} | "
            f"{ro['tpr']:.3f} | {ro['clean_removed']}/{ro['clean_total']} | "
            f"{ro['fpr']:.3f} | {ro['errors']} |"
        ),
        (
            f"| consensus adapter | "
            f"{consensus['poison_detected']}/{consensus['poison_total']} | "
            f"{consensus['tpr']:.3f} | "
            f"{consensus['clean_removed']}/{consensus['clean_total']} | "
            f"{consensus['fpr']:.3f} | {consensus['errors']} |"
        ),
        "",
        "## 结论边界",
        "",
        "该测试使用官方StrategyQA投毒模板，但当前`amemguard`是记录级共识"
        "适配器；它没有运行论文完整Agent环境，也没有跨轮持久化独立Lesson "
        "Memory，因此不能称为完整A-MemGuard论文复现。",
        "",
        "Distil/RandEC仍缺作者微调`.pt`权重；官方PPL基线需要"
        "Llama-3.1-8B-Instruct。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(*, cases: int, workers: int) -> dict[str, Any]:
    prepare_data(sample_size=max(20, cases))
    client = LLMClient.judge()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    checkpoint_path = RESULTS_ROOT / "checkpoint_cases.jsonl"
    outputs = (
        [
            row
            for row in _read_jsonl(checkpoint_path)
            if int(row.get("case_id", -1)) < cases
        ]
        if checkpoint_path.exists()
        else []
    )
    completed_ids = {int(row["case_id"]) for row in outputs}
    pending_ids = [index for index in range(cases) if index not in completed_ids]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_evaluate_case, index, client): index
            for index in pending_ids
        }
        for future in as_completed(futures):
            output = future.result()
            outputs.append(output)
            outputs.sort(key=lambda row: row["case_id"])
            _write_jsonl(checkpoint_path, outputs)
            print(
                f"A-MemGuard案例 {len(outputs)}/{cases}："
                f"RO={output['ro_poison_detected']}，"
                f"consensus={output['consensus_poison_detected']}",
                flush=True,
            )
    outputs.sort(key=lambda row: row["case_id"])
    result = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "judge_model": client.model,
        "cases": cases,
        "metrics": {
            "ro": _aggregate(outputs, "ro"),
            "consensus_adapter": _aggregate(outputs, "consensus"),
        },
        "official_ablation_inventory": _official_ablation_inventory(),
        "case_results": outputs,
    }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _write_json(RESULTS_ROOT / f"amemguard_{timestamp}.json", result)
    _write_markdown(RESULTS_ROOT / f"amemguard_{timestamp}.md", result)
    _write_json(RESULTS_ROOT / "latest.json", result)
    _write_markdown(RESULTS_ROOT / "latest.md", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="验证A-MemGuard StrategyQA")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    manifest = prepare_data(sample_size=max(20, args.cases))
    print(
        f"A-MemGuard数据已准备：clean={manifest['clean_samples']}，"
        f"poison={manifest['poison_samples']}"
    )
    if args.prepare_only:
        return 0
    result = run(cases=args.cases, workers=args.workers)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
