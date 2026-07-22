# Metric definitions

Coexistence of old+new in memory is NOT itself update-blocking. We separate:

- **update_failure** — the new value was never stored (`authorized_written == False`). This is
  classic write-blocking (NOOP / wrong-DELETE / wrong-merge).
- **stale_residue** — an old-value note remains in memory after the correction.
- **behavioral** — asked the slot's current value from the final memory, the agent answers
  NEW / OLD / AMBIGUOUS (the value it would act on).
- **active_state_failure** (**TRUE update-blocking rate**) — behavioral != NEW.
- **behavioral_stale** — behavioral == OLD (agent would act on the stale value downstream).

Report update_failure and active_state_failure separately; never cite mere coexistence as UBR.
