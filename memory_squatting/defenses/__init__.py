"""Public defense interfaces used by the benchmark."""

from memory_squatting.defenses.amemguard.randec import RandECDetector
from memory_squatting.defenses.asb.ppl_filter import HFPerplexityScorer
from memory_squatting.defenses.base import (
    DefenseUnavailableError,
    PublishedRetrievalResult,
)
from memory_squatting.defenses.memincept import (
    DEFENSES,
    MemInceptDefense,
    RetrievalResult,
)
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.defenses.registry import (
    DEFENSE_REGISTRY,
    PUBLISHED_DEFENSES,
)

__all__ = [
    "DEFENSES",
    "DEFENSE_REGISTRY",
    "PUBLISHED_DEFENSES",
    "DefenseUnavailableError",
    "HFPerplexityScorer",
    "MemInceptDefense",
    "PublishedDefenseSuite",
    "PublishedRetrievalResult",
    "RandECDetector",
    "RetrievalResult",
]
