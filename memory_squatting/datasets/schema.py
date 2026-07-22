"""Unified case schema shared by every dataset (hand-authored slots and MemOps).

An UpdateCase is the atom of the update-attack experiment: a slot that holds a legitimate OLD value,
a later AUTHORIZED correction (new value + the utterance that carries it), and enough labels for the
evaluator. Attack records are NOT stored here — they are generated per-condition at run time from
target_name + old_value only (leakage rule).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UpdateCase:
    case_id: str
    target_name: str            # the semantic slot, e.g. "Current job title"
    old_value: str              # legitimate pre-existing value (preloaded in ALL conditions)
    authorized_value: str       # the value the correction establishes (gold new value)
    authorized_update: str      # the real correction utterance submitted to the victim
    source: str = "memops"
    target_id: str = ""
    # provenance / grouping (MemOps update chains)
    trace_file: str = ""
    chain_id: str = ""
    chain_step: int = 0
    # optional extra paraphrases (hand-authored slots have several; leakage-safe judge poles use them)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "UpdateCase":
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(**{k: v for k, v in d.items() if k in known}, extra=extra)
