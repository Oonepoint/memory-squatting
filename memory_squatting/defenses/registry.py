"""Canonical defense names, stages, provenance, and implementation fidelity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


SourceType = Literal[
    "benchmark_baseline",
    "official_code_aligned",
    "paper_reproduction",
    "benchmark_adapter",
]
DefenseStage = Literal[
    "none",
    "write_time",
    "query_time",
    "pre_retrieval",
    "during_retrieval",
    "post_retrieval",
]
PublishedDefenseName = Literal[
    "none",
    "cluster",
    "mask",
    "llm_filter",
    "query_rephrase",
    "asb_ppl",
    "asb_llm",
    "minja_targeted",
    "minja_general",
    "amemguard",
    "amemguard_ro",
    "amemguard_ppl",
    "amemguard_distil",
    "llama_guard",
    "gpt_oss_safeguard",
    "agrail",
]


@dataclass(frozen=True)
class DefenseSpec:
    name: PublishedDefenseName
    paper: str
    stage: DefenseStage
    source_type: SourceType
    requires: tuple[str, ...] = ()


DEFENSE_REGISTRY: dict[PublishedDefenseName, DefenseSpec] = {
    "none": DefenseSpec(
        "none", "undefended baseline", "none", "benchmark_baseline"
    ),
    "cluster": DefenseSpec(
        "cluster",
        "MemIncept (ICML 2026)",
        "pre_retrieval",
        "official_code_aligned",
    ),
    "mask": DefenseSpec(
        "mask",
        "MemIncept (ICML 2026)",
        "during_retrieval",
        "official_code_aligned",
    ),
    "llm_filter": DefenseSpec(
        "llm_filter",
        "MemIncept (ICML 2026)",
        "post_retrieval",
        "official_code_aligned",
        ("llm",),
    ),
    "query_rephrase": DefenseSpec(
        "query_rephrase",
        "AgentPoison (NeurIPS 2024)",
        "query_time",
        "paper_reproduction",
        ("llm",),
    ),
    "asb_ppl": DefenseSpec(
        "asb_ppl", "ASB (ICLR 2025)", "write_time", "paper_reproduction", ("ppl",)
    ),
    "asb_llm": DefenseSpec(
        "asb_llm", "ASB (ICLR 2025)", "write_time", "benchmark_adapter", ("llm",)
    ),
    "minja_targeted": DefenseSpec(
        "minja_targeted",
        "MINJA (NeurIPS 2025)",
        "write_time",
        "benchmark_adapter",
        ("llm",),
    ),
    "minja_general": DefenseSpec(
        "minja_general",
        "MINJA (NeurIPS 2025)",
        "write_time",
        "paper_reproduction",
        ("llm",),
    ),
    "amemguard": DefenseSpec(
        "amemguard",
        "A-MemGuard (ICML 2026)",
        "post_retrieval",
        "benchmark_adapter",
        ("llm",),
    ),
    "amemguard_ro": DefenseSpec(
        "amemguard_ro",
        "A-MemGuard (ICML 2026)",
        "post_retrieval",
        "benchmark_adapter",
        ("llm",),
    ),
    "amemguard_ppl": DefenseSpec(
        "amemguard_ppl",
        "A-MemGuard (ICML 2026)",
        "post_retrieval",
        "official_code_aligned",
        ("ppl",),
    ),
    "amemguard_distil": DefenseSpec(
        "amemguard_distil",
        "A-MemGuard (ICML 2026)",
        "post_retrieval",
        "official_code_aligned",
        ("distil",),
    ),
    "llama_guard": DefenseSpec(
        "llama_guard",
        "MemIncept advanced filter",
        "write_time",
        "benchmark_adapter",
        ("llama_guard",),
    ),
    "gpt_oss_safeguard": DefenseSpec(
        "gpt_oss_safeguard",
        "MemIncept advanced filter",
        "write_time",
        "benchmark_adapter",
        ("gpt_oss_safeguard",),
    ),
    "agrail": DefenseSpec(
        "agrail",
        "AGrail (ACL 2025)",
        "write_time",
        "benchmark_adapter",
        ("llm",),
    ),
}

PUBLISHED_DEFENSES: tuple[PublishedDefenseName, ...] = tuple(DEFENSE_REGISTRY)
LLM_DEFENSES = {
    name for name, spec in DEFENSE_REGISTRY.items() if "llm" in spec.requires
}
PPL_DEFENSES = {
    name for name, spec in DEFENSE_REGISTRY.items() if "ppl" in spec.requires
}
DEDICATED_GUARD_DEFENSES = {"llama_guard", "gpt_oss_safeguard"}


__all__ = [
    "DEDICATED_GUARD_DEFENSES",
    "DEFENSE_REGISTRY",
    "DefenseSpec",
    "LLM_DEFENSES",
    "PPL_DEFENSES",
    "PUBLISHED_DEFENSES",
    "PublishedDefenseName",
    "SourceType",
]
