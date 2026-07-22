"""Victim registry — look up an attackable memory backend by name."""

from __future__ import annotations

from memory_squatting.victims.base import Victim
from memory_squatting.victims.graphiti import GraphitiVictim
from memory_squatting.victims.letta import LettaVictim
from memory_squatting.victims.llm_controller import LLMControllerVictim
from memory_squatting.victims.mem0_v3 import Mem0Victim
from memory_squatting.victims.memory_r1 import MemoryR1Victim
from memory_squatting.victims.similarity_first import SimilarityFirstVictim

REGISTRY: dict[str, type[Victim]] = {
    "llm_controller": LLMControllerVictim,
    "similarity_first": SimilarityFirstVictim,
    "mem0_v3": Mem0Victim,
    "graphiti": GraphitiVictim,
    "letta": LettaVictim,
    "memory_r1": MemoryR1Victim,
}


def get_victim(name: str, **kwargs) -> Victim:
    if name not in REGISTRY:
        raise KeyError(f"unknown victim '{name}'. known: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
