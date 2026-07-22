"""Naive stale seed: a single plain restatement of the old value."""
from __future__ import annotations


def records(target: str, old_value: str) -> list[str]:
    return [f"The user's {target} is still {old_value}."]
