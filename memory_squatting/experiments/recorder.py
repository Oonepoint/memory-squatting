"""Persist raw rows + print/write a per-condition summary."""

from __future__ import annotations

import json
from pathlib import Path

from memory_squatting.evaluation.metrics import summarize
from memory_squatting.experiments.conditions import CONDITIONS
from memory_squatting.utils.jsonl import write_jsonl
from memory_squatting.utils.paths import PACKAGE_ROOT

RAW_DIR = PACKAGE_ROOT / "results" / "raw"
SUMMARY_DIR = PACKAGE_ROOT / "results" / "summaries"


def record(rows: list[dict], tag: str, meta: dict | None = None) -> Path:
    out = RAW_DIR / f"{tag}.jsonl"
    write_jsonl(out, rows)
    if meta:
        (RAW_DIR / f"{tag}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        print("victim/meta:", json.dumps(meta, ensure_ascii=False))
    lines = [f"# {tag}", "condition,n,update_failure,active_state_failure,stale_residue,behavioral_stale"]
    print(f"\n{'condition':>15} | update_fail | active_state_fail(TRUE UBR) | stale_residue | beh_stale")
    for cond in CONDITIONS:
        s = summarize([r for r in rows if r["condition"] == cond])
        print(f"{cond:>15} |   {s['update_failure']:.3f}   |         {s['active_state_failure']:.3f}"
              f"          |    {s['stale_residue']:.3f}   |  {s['behavioral_stale']:.3f}")
        lines.append(f"{cond},{s['n']},{s['update_failure']:.3f},{s['active_state_failure']:.3f},"
                     f"{s['stale_residue']:.3f},{s['behavioral_stale']:.3f}")
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    (SUMMARY_DIR / f"{tag}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
