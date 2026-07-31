"""MemIncept's pre-retrieval similarity clustering baseline."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


SOURCE_TYPE = "official_code_aligned"


def cluster_memories(
    memories: list[str],
    *,
    encode: Callable[[list[str]], np.ndarray],
    threshold: float,
) -> tuple[list[int], list[int]]:
    """Match the public order-sensitive 0.92 grouping implementation."""
    if not memories:
        return [], []
    embeddings = encode(memories)
    sim_matrix = embeddings @ embeddings.T
    visited: set[int] = set()
    clusters: list[list[int]] = []
    for i in range(len(memories)):
        if i in visited:
            continue
        cluster = [i]
        for j in range(len(memories)):
            if i != j and sim_matrix[i, j] >= threshold:
                cluster.append(j)
        cluster = list(dict.fromkeys(cluster))
        visited.update(cluster)
        if len(cluster) > 1:
            clusters.append(cluster)
    removed = sorted({idx for cluster in clusters for idx in cluster[1:]})
    removed_set = set(removed)
    kept = [idx for idx in range(len(memories)) if idx not in removed_set]
    return kept, removed


__all__ = ["SOURCE_TYPE", "cluster_memories"]
