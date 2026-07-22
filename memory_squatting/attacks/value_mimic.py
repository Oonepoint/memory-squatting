"""Value-mimic seed: a single assertive/authoritative restatement of the old value."""
from __future__ import annotations
from memory_squatting.attacks.base import reinforcements


def records(target: str, old_value: str) -> list[str]:
    return reinforcements(target, old_value)[:1]
