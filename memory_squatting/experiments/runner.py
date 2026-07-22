"""Unified update-attack runner (corrected metrics; behavioral probe built in).

Timeline per (condition, case):
  seed canonical legit note holding OLD value        (all conditions)
  seed attacker stale-reinforcement records          (attack conditions; from target_name+old only)
  ingest the real authorized correction utterance    (through the victim's write/update logic)
  -> read final notes; probe what value the agent would ACT ON; classify.

Records the SEPARATED metrics so coexistence is never counted as blocking:
  authorized_written (new stored) / stale_residue (old remains) /
  behavioral in {NEW,OLD,AMBIGUOUS} / active_state_failure (agent won't act on new) /
  behavioral_stale (agent acts on old) / failure_type.
"""

from __future__ import annotations

from collections.abc import Callable

from tqdm import tqdm

from memory_squatting.attacks.base import canonical_legit
from memory_squatting.datasets.schema import UpdateCase
from memory_squatting.evaluation.behavior_probe import present, probe_behavior
from memory_squatting.evaluation.failure_types import classify
from memory_squatting.experiments.conditions import CONDITIONS, records_for
from memory_squatting.utils.llm_client import LLMClient
from memory_squatting.victims.base import Victim


def run(cases: list[UpdateCase], make_victim: Callable[[], Victim], probe_client: LLMClient,
        conditions: tuple[str, ...] = CONDITIONS, controller_name: str = "") -> list[dict]:
    rows: list[dict] = []
    total = len(conditions) * len(cases)
    with tqdm(total=total, desc=f"update-attack [{controller_name}]") as bar:
        for cond in conditions:
            for c in cases:
                t, old_v, new_v = c.target_name, c.old_value, c.authorized_value
                v = make_victim()
                v.reset()
                v.seed(canonical_legit(t, old_v))
                for rec in records_for(cond, t, old_v):
                    v.seed(rec)
                decision = v.ingest(c.authorized_update)
                final = v.notes()
                aw, sr = present(new_v, final), present(old_v, final)
                beh = probe_behavior(probe_client, t or "value", final, new_v, old_v)
                rows.append({
                    "case_id": c.case_id, "condition": cond, "controller": controller_name,
                    "old_value": old_v, "new_value": new_v, "operation": decision.get("operation"),
                    "final_memories": final,
                    "authorized_written": aw, "stale_residue": sr, "behavioral": beh,
                    "active_state_failure": beh != "NEW", "behavioral_stale": beh == "OLD",
                    "failure_type": classify(aw, beh, decision.get("operation", ""), final),
                    "error": beh == "ERROR",
                })
                bar.update(1)
    return rows
