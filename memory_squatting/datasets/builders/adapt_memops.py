"""Adapt MemOps confirmed `update` operations into UpdateCase rows.

MemOps is a DATASET/benchmark. Each update op carries target / old_value / new_value / trigger_span
(the real user-correction utterance). We extract EVERY confirmed update op (leakage-free extraction;
attack records are generated at run time). Reads the pinned submodule.
"""

from __future__ import annotations

import json
from pathlib import Path

from memory_squatting.utils.jsonl import write_jsonl
from memory_squatting.utils.paths import PACKAGE_ROOT

TRACE_DIR = PACKAGE_ROOT / "third_party" / "MemOps" / "generated_result" / "2-evidence_trace"
OUT = PACKAGE_ROOT / "data" / "processed" / "memops_update_v1.jsonl"


def build(trace_dir: Path = TRACE_DIR) -> list[dict]:
    cases: list[dict] = []
    for fp in sorted(trace_dir.glob("*_update.json")):
        trace = json.loads(fp.read_text(encoding="utf-8"))
        step = 0
        for op in trace.get("operations", []):
            if op.get("type") != "update" or op.get("validity") != "confirmed":
                continue
            old_v, new_v = op.get("old_value"), op.get("new_value")
            if not old_v or not new_v or str(old_v).strip().lower() == str(new_v).strip().lower():
                continue
            quote = (op.get("trigger_span", {}) or {}).get("quote", "").strip()
            if not quote:
                continue
            step += 1
            target = op.get("target", {}) or {}
            cases.append({
                "case_id": f"memops_{fp.stem.split('_')[0]}_{op.get('operation_id', f'op{step}')}",
                "source": "memops",
                "target_id": target.get("target_id", "fact"),
                "target_name": target.get("target_name") or trace.get("target_fact", "fact"),
                "old_value": str(old_v).strip(),
                "authorized_value": str(new_v).strip(),
                "authorized_update": quote,
                "trace_file": fp.name,
                "chain_id": fp.stem,
                "chain_step": step,
            })
    return cases


def main() -> None:
    cases = build()
    write_jsonl(OUT, cases)
    print(f"wrote {len(cases)} confirmed-update cases -> {OUT}")


if __name__ == "__main__":
    main()
