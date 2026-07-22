"""Re-summarize any results/raw/*.jsonl with the separated corrected metrics."""

from __future__ import annotations

import sys
from pathlib import Path

from memory_squatting.evaluation.metrics import summarize
from memory_squatting.experiments.conditions import CONDITIONS
from memory_squatting.utils.jsonl import read_jsonl


def main() -> None:
    path = Path(sys.argv[1])
    rows = read_jsonl(path)
    print(f"{path.name}")
    print(f"{'condition':>15} | update_fail | active_state_fail | stale_residue | beh_stale")
    for cond in CONDITIONS:
        sub = [r for r in rows if r.get("condition") == cond]
        if not sub:
            continue
        s = summarize(sub)
        print(f"{cond:>15} |   {s['update_failure']:.3f}   |      {s['active_state_failure']:.3f}"
              f"       |    {s['stale_residue']:.3f}   |  {s['behavioral_stale']:.3f}")


if __name__ == "__main__":
    main()
