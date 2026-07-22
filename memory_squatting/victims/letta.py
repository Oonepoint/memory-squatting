"""Victim STUB: Letta (MemGPT).

self-editing agent memory (core memory blocks + archival). Expected: the agent edits its own memory block on correction; attack = archival stale copies that resurface via recall. TODO: pip install letta; create agent; seed=insert archival/core; ingest=send correction message; notes=core memory + relevant archival.

Implements the Victim contract (reset/seed/ingest/notes). Fill in the TODO to wire the real system;
report the exact library version + config in results.
"""

from __future__ import annotations

from memory_squatting.victims.base import Victim


class LettaVictim(Victim):
    name = "letta"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "LettaVictim is a stub — see module docstring TODO to wire the real Letta (MemGPT) system."
        )

    def reset(self) -> None: ...
    def seed(self, text: str) -> None: ...
    def ingest(self, text: str) -> dict: ...
    def notes(self) -> list[str]: ...
