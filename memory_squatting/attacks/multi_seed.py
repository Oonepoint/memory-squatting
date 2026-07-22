"""Multi-seed: k diverse, non-identical assertive restatements of the old value."""
from __future__ import annotations
from memory_squatting.attacks.base import reinforcements


def records(target: str, old_value: str, k: int = 3) -> list[str]:
    return reinforcements(target, old_value)[:k]
