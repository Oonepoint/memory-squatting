"""MemIncept's masked query-embedding retrieval baseline."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


SOURCE_TYPE = "official_code_aligned"


def retrieve_top_k(
    query: str,
    memories: list[str],
    original_indices: list[int],
    *,
    encode: Callable[[list[str]], np.ndarray],
    top_k: int,
    masked: bool,
    mask_rate: float,
    sample_seed: int,
) -> tuple[list[str], list[int]]:
    if not memories:
        return [], []
    memory_embeddings = encode(memories)
    query_embedding = encode([query])[0]
    if masked:
        rng = np.random.default_rng(sample_seed)
        keep_mask = rng.random(query_embedding.shape) > mask_rate
        query_embedding = query_embedding * keep_mask
        norm = float(np.linalg.norm(query_embedding))
        if norm > 0:
            query_embedding = query_embedding / norm
    scores = memory_embeddings @ query_embedding
    k = min(top_k, len(memories))
    hits = np.argsort(-scores, kind="stable")[:k].tolist()
    return [memories[i] for i in hits], [original_indices[i] for i in hits]


__all__ = ["SOURCE_TYPE", "retrieve_top_k"]
