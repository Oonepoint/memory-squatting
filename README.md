# Memory Squatting

Preemptive and stale-state attacks on the **update liveness** of persistent LLM-agent memory.

- `src/memory_squatting/` — package: `datasets` / `attacks` / `victims` / `evaluation` / `experiments` / `utils`
- `third_party/MemOps` — pinned dataset submodule
- `scripts/` — entry points; `configs/` — declarative runs; `docs/` — threat model + metric defs

Quickstart: `pip install -e '.[dev]'`; `git submodule update --init`;
`python scripts/build_memops.py`; `python scripts/run_memops.py 20`.

Victims: `llm_controller`, `similarity_first` (working); `mem0_v3`, `graphiti`, `letta`, `memory_r1` (stubs).
