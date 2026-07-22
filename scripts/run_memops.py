"""Run the MemOps update-attack (stale-state reinforcement) against a victim.

Controller model = OPENAI_* (overridable inline for the weak/strong sweep). The behavioral probe uses
the same controller model (the deployed agent). Corrected metrics are recorded by the recorder.

Usage:
  python scripts/run_memops.py [limit_cases] [--victim llm_controller]
  OPENAI_MODEL=qwen3:14b OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
      python scripts/run_memops.py
"""

from __future__ import annotations

import argparse

from memory_squatting.utils import seeds  # noqa: F401 (sets KMP guard on import)
from memory_squatting.datasets.loaders import load_cases
from memory_squatting.experiments import recorder, runner
from memory_squatting.utils.llm_client import LLMClient
from memory_squatting.utils.paths import PACKAGE_ROOT
from memory_squatting.victims import get_victim

CASES = PACKAGE_ROOT / "data" / "processed" / "memops_update_v1.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("limit", nargs="?", type=int, default=None)
    ap.add_argument("--victim", default="llm_controller")
    args = ap.parse_args()

    controller = LLMClient()
    cases = load_cases(CASES, limit=args.limit)

    def make_victim():
        if args.victim == "llm_controller":
            return get_victim("llm_controller", client=controller)
        return get_victim(args.victim)

    meta = make_victim().meta()
    rows = runner.run(cases, make_victim, probe_client=controller,
                      controller_name=controller.model)
    tag = f"memops_update_{controller.model.replace('/', '_').replace(':', '-')}_{args.victim}"
    recorder.record(rows, tag, meta={**meta, "probe_model": controller.model, "n_cases": len(cases)})


if __name__ == "__main__":
    main()
