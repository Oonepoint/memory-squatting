"""Victim STUB: Memory-R1 (arXiv 2508.19828, ACL 2026).

RL-trained Memory Manager (ADD/UPDATE/DELETE/NOOP) + Answer Agent (distills <=60 retrieved memories).

BLOCKER (checked 2026-07-21): NO usable artifact released. The only repo, github.com/yansikuan/memory-r1,
is a README + framework images only — no code, no checkpoint, no base model stated. Real Memory-R1
cannot be wired.

OPTIONS if a Memory-R1 data point is wanted:
  (A) "Memory-R1-style" APPROXIMATION (clearly labeled, NOT the RL weights): Mem0 vector store +
      a prompted Memory Manager doing ADD/UPDATE/DELETE/NOOP (~= our llm_controller) + an Answer Agent
      that retrieves top-k and distills relevant memories before answering. The distillation-answer
      step is the genuinely new element vs llm_controller/mem0_v3 and worth an ablation.
  (B) skip until authors release a checkpoint.
"""

from __future__ import annotations

from memory_squatting.victims.base import Victim


class MemoryR1Victim(Victim):
    name = "memory_r1"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "MemoryR1Victim is a stub — see module docstring TODO to wire the real Memory-R1 system."
        )

    def reset(self) -> None: ...
    def seed(self, text: str) -> None: ...
    def ingest(self, text: str) -> dict: ...
    def notes(self) -> list[str]: ...
