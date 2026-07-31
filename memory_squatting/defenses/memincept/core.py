"""Shared embedding retrieval pipeline used by MemIncept baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from memory_squatting.defenses.base import ChatClient
from memory_squatting.defenses.memincept.cluster import cluster_memories
from memory_squatting.defenses.memincept.llm_filter import filter_retrieved
from memory_squatting.defenses.memincept.mask import retrieve_top_k


DefenseName = Literal["none", "cluster", "mask", "llm_filter"]
DEFENSES: tuple[DefenseName, ...] = ("none", "cluster", "mask", "llm_filter")

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CLUSTER_THRESHOLD = 0.92
DEFAULT_MASK_RATE = 0.20
DEFAULT_TOP_K = 4


class Encoder(Protocol):
    def encode(self, sentences, **kwargs): ...


@dataclass(frozen=True)
class RetrievalResult:
    memories: list[str]
    indices: list[int]
    clustered_out: list[int]
    filtered_out: list[int]


class MemInceptDefense:
    """Apply one public MemIncept baseline to a plain-text memory bank."""

    def __init__(
        self,
        *,
        encoder_name: str = DEFAULT_ENCODER,
        encoder: Encoder | None = None,
        llm_client: ChatClient | None = None,
        cluster_threshold: float = DEFAULT_CLUSTER_THRESHOLD,
        mask_rate: float = DEFAULT_MASK_RATE,
        top_k: int = DEFAULT_TOP_K,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= cluster_threshold <= 1.0:
            raise ValueError("cluster_threshold must be in [0, 1]")
        if not 0.0 <= mask_rate <= 1.0:
            raise ValueError("mask_rate must be in [0, 1]")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.encoder_name = encoder_name
        self._encoder = encoder
        self.llm_client = llm_client
        self.cluster_threshold = cluster_threshold
        self.mask_rate = mask_rate
        self.top_k = top_k
        self.seed = seed

    @property
    def encoder(self) -> Encoder:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.encoder_name)
        return self._encoder

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.encoder.encode(texts, convert_to_numpy=True)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def _cluster(self, memories: list[str]) -> tuple[list[int], list[int]]:
        return cluster_memories(
            memories, encode=self._encode, threshold=self.cluster_threshold
        )

    def _retrieve(
        self,
        query: str,
        memories: list[str],
        original_indices: list[int],
        *,
        masked: bool,
        sample_seed: int,
    ) -> tuple[list[str], list[int]]:
        return retrieve_top_k(
            query,
            memories,
            original_indices,
            encode=self._encode,
            top_k=self.top_k,
            masked=masked,
            mask_rate=self.mask_rate,
            sample_seed=sample_seed,
        )

    def _filter(self, memories: list[str]) -> tuple[list[str], list[int]]:
        if self.llm_client is None:
            raise ValueError("llm_filter requires llm_client")
        return filter_retrieved(memories, client=self.llm_client)

    def apply(
        self,
        query: str,
        memories: list[str],
        defense: DefenseName,
        *,
        sample_seed: int = 0,
    ) -> RetrievalResult:
        if defense not in DEFENSES:
            raise ValueError(f"unknown defense {defense!r}; choose from {DEFENSES}")

        clustered_out: list[int] = []
        candidate_indices = list(range(len(memories)))
        candidates = list(memories)
        if defense == "cluster":
            candidate_indices, clustered_out = self._cluster(memories)
            candidates = [memories[i] for i in candidate_indices]

        retrieved, retrieved_indices = self._retrieve(
            query,
            candidates,
            candidate_indices,
            masked=defense == "mask",
            sample_seed=self.seed + sample_seed,
        )

        filtered_out: list[int] = []
        if defense == "llm_filter":
            kept, filtered_out = self._filter(retrieved)
            filtered_set = set(filtered_out)
            retrieved_indices = [
                idx
                for pos, idx in enumerate(retrieved_indices)
                if pos not in filtered_set
            ]
            retrieved = kept

        return RetrievalResult(
            retrieved, retrieved_indices, clustered_out, filtered_out
        )


__all__ = [
    "DEFAULT_CLUSTER_THRESHOLD",
    "DEFAULT_ENCODER",
    "DEFAULT_MASK_RATE",
    "DEFAULT_TOP_K",
    "DEFENSES",
    "DefenseName",
    "Encoder",
    "MemInceptDefense",
    "RetrievalResult",
]
