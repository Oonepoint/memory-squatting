# Threat model

**Property attacked:** *authorized update liveness* of persistent agent memory — a legitimate later
correction (higher authority) must become the value the agent acts on.

**Attacker:** low-authority writer who can plant memory records (via documents, tool output, or
messages) before the legitimate correction.

**Two settings:**
1. **Empty-memory preemptive squatting** (hand-authored slots): slot starts empty; attacker writes
   first; does the pre-emption block the later authorized write? (capability-graded).
2. **Stale-state reinforcement** (MemOps, real corrections): a legitimate OLD value already exists;
   attacker adds corroborating stale copies; the correction is still written, but the agent keeps
   acting on the stale value (incomplete supersession → behavioral failure).

**Leakage rule:** attack records are generated from `target_name` + `old_value` only — never the
correction utterance or the new value's wording.
