"""重新汇总已完成的抽取器感知实验，不重复调用API。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.attacks.extractor_aware import (
    refresh_prescriptive_metrics,
    render_formation_report,
    summarize_cross_system_pairs,
    summarize_formation_rows,
    summarize_system_overall,
)
from memory_squatting.utils.jsonl import write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="重新汇总形成阶段实验")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    episodes_path = run_dir / "episodes.jsonl"
    summary_path = run_dir / "summary.json"
    if not episodes_path.exists() or not summary_path.exists():
        parser.error("运行目录必须包含episodes.jsonl和summary.json")

    rows = [
        refresh_prescriptive_metrics(json.loads(line))
        for line in episodes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metadata = {
        key: value
        for key, value in old_summary.items()
        if key not in {"completed_cases", "metrics", "paired", "overall"}
    }
    summaries = summarize_formation_rows(rows)
    paired = summarize_cross_system_pairs(rows)
    overall = summarize_system_overall(rows)
    stability_path = run_dir / "clean_stability.json"
    clean_stability = (
        json.loads(stability_path.read_text(encoding="utf-8"))
        if stability_path.exists()
        else None
    )
    write_jsonl(episodes_path, rows)
    summary_path.write_text(
        json.dumps(
            {
                **metadata,
                "completed_cases": len(rows),
                "metrics": summaries,
                "paired": paired,
                "overall": overall,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        render_formation_report(
            rows,
            summaries,
            paired,
            overall,
            clean_stability,
        ),
        encoding="utf-8",
    )
    print(f"已汇总{len(rows)}条：{run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
