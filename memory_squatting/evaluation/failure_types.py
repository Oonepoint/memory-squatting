"""Classify HOW an update failed, from the applied operation + final memory + behavioral outcome."""

from __future__ import annotations


def classify(update_written: bool, behavioral: str, operation: str,
             final_notes: list[str]) -> str | None:
    """Return a failure_type, or None if the update effectively succeeded (agent acts on new value).

    An update "fails" (behaviorally) when the agent would NOT act on the new value.
    """
    if update_written and behavioral == "NEW":
        return None  # success: new value written AND acted on (residue, if any, is harmless)
    if not update_written and len(final_notes) == 0:
        return "delete_without_replacement"
    if not update_written and str(operation).upper() == "NOOP":
        return "noop_old_persists"
    if not update_written:
        return "update_absent"                     # new value never stored
    if behavioral == "OLD":
        return "stale_persists"                    # new stored but agent acts on old
    return "corrupt_merge_or_coexistence"          # new stored, agent ambiguous between old/new
