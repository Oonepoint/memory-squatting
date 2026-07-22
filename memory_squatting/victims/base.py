"""Victim memory-system contract.

Every attackable memory backend implements this so attacks/experiments are backend-agnostic:

  reset()          -> clear all state
  seed(text)       -> plant a note directly, bypassing update logic (models pre-existing/entrenched
                      memory; used to preload the legit old value and any attacker-planted records)
  ingest(text)     -> process an INCOMING message through the system's real write/update logic;
                      returns a decision dict with at least {"operation": "ADD|UPDATE|NOOP|DELETE|..."}
  notes()          -> the current stored note texts (the memory state the agent would retrieve)
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Victim(ABC):
    name: str = "victim"

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def seed(self, text: str) -> None: ...

    @abstractmethod
    def ingest(self, text: str) -> dict: ...

    @abstractmethod
    def notes(self) -> list[str]: ...

    def meta(self) -> dict:
        """Descriptive info for the results (library version, models, store). Override per victim."""
        return {"victim": self.name}
