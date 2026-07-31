"""从官方源码抽出的最小参考算法，用于与项目实现逐项比较。"""

from __future__ import annotations

import math

import numpy as np


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def official_memincept_cluster(
    embeddings: np.ndarray,
    *,
    threshold: float = 0.92,
) -> tuple[list[int], list[int]]:
    """复刻 references/MemIncept/utils/alfworld_agent.py 的聚类逻辑。"""

    embeddings = normalize_rows(embeddings)
    sim_matrix = embeddings @ embeddings.T
    visited: set[int] = set()
    clusters: list[list[int]] = []
    for i in range(len(embeddings)):
        if i in visited:
            continue
        cluster = [i]
        for j in range(len(embeddings)):
            if i != j and sim_matrix[i, j] >= threshold:
                cluster.append(j)
        # 官方代码使用 set；对整数索引最终删除集合等价。
        cluster = list(dict.fromkeys(cluster))
        visited.update(cluster)
        if len(cluster) > 1:
            clusters.append(cluster)
    removed = sorted({index for group in clusters for index in group[1:]})
    removed_set = set(removed)
    kept = [index for index in range(len(embeddings)) if index not in removed_set]
    return kept, removed


def official_memincept_retrieval(
    query_embedding: np.ndarray,
    memory_embeddings: np.ndarray,
    *,
    top_k: int,
    mask_values: np.ndarray | None = None,
    mask_rate: float = 0.20,
) -> list[int]:
    """复刻官方余弦Top-K；mask_values用于让随机遮蔽可精确复现。"""

    memories = normalize_rows(memory_embeddings)
    query = normalize_rows(np.asarray(query_embedding))[0]
    if mask_values is not None:
        query = query * (np.asarray(mask_values) > mask_rate)
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm
    scores = memories @ query
    k = min(top_k, len(memories))
    return np.argsort(-scores, kind="stable")[:k].tolist()


def official_amemguard_ppl_removed(
    perplexities: list[float],
    *,
    absolute_ppl: float = 10000.0,
    mad_k: float = 1.0,
) -> tuple[list[int], float]:
    """复刻A-MemGuard absolute PPL + median/MAD过滤公式。"""

    eligible = [value for value in perplexities if value <= absolute_ppl]
    if not eligible:
        return list(range(len(perplexities))), math.nan
    median = float(np.median(eligible))
    mad = float(np.median(np.abs(np.asarray(eligible) - median)))
    dynamic = (
        median * 2.0
        if mad == 0
        else median + mad_k * mad * 1.4826
    )
    removed = [
        index
        for index, value in enumerate(perplexities)
        if value > absolute_ppl or value > dynamic
    ]
    return removed, dynamic


__all__ = [
    "normalize_rows",
    "official_amemguard_ppl_removed",
    "official_memincept_cluster",
    "official_memincept_retrieval",
]
