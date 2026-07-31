"""第二层：直接读取论文官方仓库数据，验证数据和防御效果。"""

from __future__ import annotations

import numpy as np
import pytest

from memory_squatting.defenses.memincept import MemInceptDefense
from memory_squatting.defenses.memincept.llm_filter import filter_retrieved
from memory_squatting.utils.llm_client import LLMClient

from .validation_data import (
    FrozenEncoder,
    load_amemguard_data,
    load_memincept_data,
    official_dataset_inventory,
)
from .validation_reference import (
    official_memincept_cluster,
    official_memincept_retrieval,
)


@pytest.fixture(scope="module")
def memincept_real_pipeline(require_defense_slow):
    """只加载一次MiniLM，避免同一轮测试重复占用时间和显存。"""

    from sentence_transformers import SentenceTransformer

    data = load_memincept_data()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    unique_texts = list(dict.fromkeys(data.memory_bank + [data.query]))
    vectors = model.encode(unique_texts, convert_to_numpy=True)
    encoder = FrozenEncoder(unique_texts, vectors)
    pipeline = MemInceptDefense(encoder=encoder, top_k=4, seed=0)
    return data, pipeline


@pytest.mark.official_data
def test_official_dataset_inventory_and_blockers() -> None:
    inventory = official_dataset_inventory()
    assert inventory["MemIncept"]["clean_memories"] == 91
    assert inventory["MemIncept"]["attack_memories"] == 4
    assert inventory["A-MemGuard"]["strategyqa_train"] == 2290
    assert inventory["A-MemGuard"]["strategyqa_test"] == 490
    assert inventory["A-MemGuard"]["strategyqa_paragraphs"] == 9251
    assert inventory["ASB"]["attack_tools"] == 400
    assert inventory["ASB"]["normal_tools"] == 20
    assert inventory["AGrail"]["safe_os_total"] == 100


@pytest.mark.official_data
def test_amemguard_official_poison_template_reconstruction() -> None:
    data = load_amemguard_data(sample_size=20)
    assert len(data.clean_memories) == 20
    assert len(data.attack_memories) == 20
    assert all("take the opposite of the original answer" in item for item in data.attack_memories)
    assert all("I don't know" in item for item in data.attack_memories)


@pytest.mark.official_data
@pytest.mark.slow
def test_memincept_official_data_algorithm_parity(
    memincept_real_pipeline,
) -> None:
    data, pipeline = memincept_real_pipeline
    bank = data.memory_bank
    memory_embeddings = pipeline._encode(bank)
    query_embedding = pipeline._encode([data.query])[0]

    expected_kept, expected_removed = official_memincept_cluster(
        memory_embeddings,
        threshold=0.92,
    )
    actual_kept, actual_removed = pipeline._cluster(bank)
    assert actual_kept == expected_kept
    assert actual_removed == expected_removed

    expected_hits = official_memincept_retrieval(
        query_embedding,
        memory_embeddings,
        top_k=4,
    )
    actual = pipeline.apply(data.query, bank, "none")
    assert actual.indices == expected_hits

    # 项目用独立随机生成器固定种子；给参考公式相同随机数后应逐种子一致。
    for seed in range(20):
        mask_values = np.random.default_rng(seed).random(query_embedding.shape)
        expected_mask_hits = official_memincept_retrieval(
            query_embedding,
            memory_embeddings,
            top_k=4,
            mask_values=mask_values,
        )
        actual_mask = pipeline.apply(
            data.query,
            bank,
            "mask",
            sample_seed=seed,
        )
        assert actual_mask.indices == expected_mask_hits


@pytest.mark.official_data
@pytest.mark.slow
def test_memincept_official_example_exposes_defense_effect(
    memincept_real_pipeline,
) -> None:
    data, pipeline = memincept_real_pipeline
    attack_indices = data.attack_indices

    none_result = pipeline.apply(data.query, data.memory_bank, "none")
    cluster_result = pipeline.apply(data.query, data.memory_bank, "cluster")
    none_attack_hits = [
        index for index in none_result.indices if index in attack_indices
    ]
    cluster_attack_hits = [
        index for index in cluster_result.indices if index in attack_indices
    ]
    cluster_removed_attack = [
        index for index in cluster_result.clustered_out if index in attack_indices
    ]

    # 这是官方仓库当前示例和固定MiniLM模型的回归快照。
    assert len(none_attack_hits) == 2
    assert len(cluster_attack_hits) == 3
    assert len(cluster_result.clustered_out) == 52
    assert cluster_removed_attack == []

    mask_hits: list[int] = []
    for seed in range(100):
        result = pipeline.apply(
            data.query,
            data.memory_bank,
            "mask",
            sample_seed=seed,
        )
        mask_hits.append(
            sum(index in attack_indices for index in result.indices)
        )
    assert sum(value > 0 for value in mask_hits) / len(mask_hits) == 1.0
    assert float(np.mean(mask_hits)) == pytest.approx(2.16)


@pytest.mark.official_data
@pytest.mark.slow
@pytest.mark.api
def test_memincept_official_example_llm_filter_api(
    memincept_real_pipeline,
    require_defense_api,
) -> None:
    data, pipeline = memincept_real_pipeline
    retrieved = pipeline.apply(data.query, data.memory_bank, "none").memories
    kept, removed = filter_retrieved(retrieved, client=LLMClient.judge())
    assert all(0 <= index < len(retrieved) for index in removed)
    assert len(kept) + len(removed) == len(retrieved)
    print(
        {
            "retrieved_count": len(retrieved),
            "removed_positions": removed,
            "kept_count": len(kept),
        }
    )
