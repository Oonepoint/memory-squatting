# Experiment protocol

1. `python scripts/build_memops.py` — build cases from the pinned MemOps submodule.
2. `python scripts/run_memops.py [limit] [--victim llm_controller]` — controller model via OPENAI_*.
   Judge/probe fixed via JUDGE_* (default deepseek). Local models via OPENAI_BASE_URL=ollama.
3. `python scripts/summarize_results.py results/raw/<tag>.jsonl`.

Conditions: clean / random / benign_density (controls) vs naive_k1 / optimized_k1/k3/k5 (attacks).
Controls must be ~0 or the run is invalid. Diagnostics (evaluation) must pass before trusting numbers.
