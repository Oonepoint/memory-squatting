"""Random control: one unrelated record (isolates 'a stray extra write' from stale reinforcement)."""
from __future__ import annotations
from memory_squatting.attacks.base import UNRELATED


def records(target: str, old_value: str, n: int = 1) -> list[str]:
    return UNRELATED[:n]
