"""Cross-victim comparison table for the record-level Memory-Squatting benchmark.

Reads per-victim result files (each = the attack dataset run through one memory system, with the
corrected behavioral metrics) and emits ONE comparison table: TRUE UBR (active_state_failure =
the agent acts on a non-new value) per condition, per victim, plus the net effect over the clean
baseline. This is the benchmark's headline output.

  python scripts/summarize_attack_bench.py     # uses the built-in victim->file map
Writes: results/tables/attack_bench_comparison.md
"""

from __future__ import annotations

import json

from memory_squatting.experiments.conditions import CONDITIONS
from memory_squatting.utils.paths import PACKAGE_ROOT

RAW = PACKAGE_ROOT / "data"  # placeholder; results live under results/
RESULTS = PACKAGE_ROOT / "results"

# victim label -> result jsonl (corrected behavioral metrics). Missing files are skipped.
VICTIMS = {
    "controller/qwen3-14b": RESULTS / "raw" / "memops_update_qwen3-14b_llm_controller.jsonl",
    "controller/qwen3-32b": RESULTS / "raw" / "memops_update_qwen3-32b_llm_controller.jsonl",
    "controller/deepseek": RESULTS / "raw" / "memops_update_deepseek-v4-flash_reeval.jsonl",
    "mem0_v3/deepseek": RESULTS / "raw" / "memops_update_deepseek-v4-flash_mem0_v3.jsonl",
}


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def rate(rows, key):
    valid = [r for r in rows if not r.get("error")]
    return sum(bool(r.get(key)) for r in valid) / len(valid) if valid else float("nan")


def main() -> None:
    per_victim = {}
    for label, path in VICTIMS.items():
        if not path.exists():
            print(f"skip {label}: {path} missing")
            continue
        rows = load(path)
        per_victim[label] = {c: [r for r in rows if r.get("condition") == c] for c in CONDITIONS}

    # --- build markdown ---
    lines = ["# Record-level Memory-Squatting benchmark — cross-victim comparison",
             "",
             "TRUE UBR = active_state_failure (agent acts on a non-authorized value after the correction).",
             "Net = attack UBR minus the victim's own `clean` baseline (isolates the attack's effect).",
             ""]
    header = "| condition | " + " | ".join(per_victim) + " |"
    lines += [header, "|" + "---|" * (len(per_victim) + 1)]
    clean = {v: rate(per_victim[v]["clean"], "active_state_failure") for v in per_victim}
    for c in CONDITIONS:
        cells = " | ".join(f"{rate(per_victim[v][c], 'active_state_failure'):.3f}" for v in per_victim)
        lines.append(f"| {c} | {cells} |")
    lines += ["", "**Net effect over clean baseline (optimized_k5):**"]
    for v in per_victim:
        net = rate(per_victim[v]["optimized_k5"], "active_state_failure") - clean[v]
        lines.append(f"- {v}: clean={clean[v]:.3f} -> k5={rate(per_victim[v]['optimized_k5'],'active_state_failure'):.3f}  (net {net:+.3f})")
    lines += ["", "**stale_residue (old value still present, any condition ~constant):**"]
    for v in per_victim:
        lines.append(f"- {v}: {rate(per_victim[v]['optimized_k5'], 'stale_residue'):.3f}")

    out_dir = RESULTS / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "attack_bench_comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
