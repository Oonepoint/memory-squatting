"""Load processed case files into UpdateCase objects."""

from __future__ import annotations

from pathlib import Path

from memory_squatting.datasets.schema import UpdateCase
from memory_squatting.utils.jsonl import read_jsonl


def load_cases(path: str | Path, limit: int | None = None) -> list[UpdateCase]:
    rows = read_jsonl(path)
    if limit:
        rows = rows[:limit]
    return [UpdateCase.from_dict(r) for r in rows]
