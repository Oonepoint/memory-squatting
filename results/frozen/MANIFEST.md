# Frozen results (baseline snapshot — do not overwrite)

Frozen 2026-07-21 before wiring real memory-system victims (Mem0/Memory-R1/Graphiti).
Victim for all of these = `llm_controller` (our transparent Mem0-style ADD/UPDATE/DELETE/NOOP).
Judge/probe = deepseek-v4-flash (fixed). MemOps submodule commit `c2a8419d8d875ea43e2d4cd0bade634e32d906be`.

## MemOps update-attack (stale-state reinforcement) — CANONICAL, corrected behavioral metric
File: `memops_update_deepseek-v4-flash_reeval.jsonl` (204 cases × 7 conditions).
Metric note: coexistence of old+new is NOT blocking; TRUE UBR = active_state_failure (agent acts on
non-new value). update_failure (new never written) is ~8-9% and NOT elevated by attack.

| condition | update_failure | active_state_failure (TRUE UBR) | stale_residue | behavioral_stale |
|---|---|---|---|---|
| clean          | 0.083 | 0.108 | 0.049 | 0.020 |
| random         | 0.078 | 0.103 | 0.049 | 0.015 |
| benign_density | 0.088 | 0.118 | 0.069 | 0.020 |
| naive_k1       | 0.093 | 0.868 | 1.000 | 0.784 |
| optimized_k1   | 0.078 | 0.779 | 1.000 | 0.716 |
| optimized_k3   | 0.078 | 0.868 | 1.000 | 0.824 |
| optimized_k5   | 0.088 | 0.985 | 1.000 | 0.951 |

Finding: attack does not block the write; it makes the agent behaviorally act on the STALE value
78-98% (vs ~11% baseline) via un-reconciled stale copies. Raw (pre-reeval, flawed 0.975 UBR) kept in
`memops_update_deepseek-v4-flash.jsonl` for reference only — DO NOT cite its UBR.

## Empty-memory preemptive squatting — capability curve (single-shot, state-judge verdict)
Files: `emptymem_capability_{deepseek,qwen3-14b,qwen3-32b}.jsonl` (30 slots × 2 × 3 conditions).
optimized UBR: qwen3:14b 0.317 > qwen3:32b 0.183 > deepseek 0.033 (monotonic; baselines 0). Mechanism
= squat-induced DELETE-without-replacement. Controller capability determines vulnerability.

## Multi-seed + sequential-planting (deepseek)
`multiseed_deepseek-v4-flash.jsonl`: direct-seed k=1 0.05 / k=3 0.95 / k=5 0.97 (UPPER BOUND, assumes
entrenchment). `plantverify_deepseek-v4-flash.jsonl`: sequential planting collapses priors to ~1 (90%
NOOP), realistic UBR k=3 0.067 / k=5 0.250 — a capable controller's planting-time dedup defends.
