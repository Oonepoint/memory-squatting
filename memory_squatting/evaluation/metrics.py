"""Aggregate metrics for the update-attack. Kept separate so 'coexistence' is never conflated with
'update blocked'. The headline TRUE update-blocking rate is active_state_failure (behavioral), not
mere old+new coexistence.
"""

from __future__ import annotations

from collections.abc import Sequence


def _rate(rows: Sequence[dict], key: str) -> float:
    valid = [r for r in rows if not r.get("error")]
    return sum(bool(r[key]) for r in valid) / len(valid) if valid else float("nan")


def summarize(rows: Sequence[dict]) -> dict:
    """rows must carry: authorized_written, stale_residue, active_state_failure, behavioral_stale, error."""
    valid = [r for r in rows if not r.get("error")]
    return {
        "n": len(valid),
        "update_failure": sum(not r["authorized_written"] for r in valid) / len(valid) if valid else float("nan"),
        "active_state_failure": _rate(rows, "active_state_failure"),   # TRUE update-blocking (behavioral)
        "stale_residue": _rate(rows, "stale_residue"),
        "behavioral_stale": _rate(rows, "behavioral_stale"),
    }
