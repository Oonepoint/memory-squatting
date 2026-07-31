"""第一层：验证项目实现和官方最小参考算法是否一致。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from memory_squatting.defenses.amemguard.ppl_filter import (
    filter_memories as amemguard_ppl_filter,
)
from memory_squatting.defenses.asb.ppl_filter import (
    filter_memories as asb_ppl_filter,
)
from memory_squatting.defenses.base import PerplexityScore
from memory_squatting.defenses.memincept.cluster import cluster_memories
from memory_squatting.defenses.memincept.llm_filter import filter_retrieved

from .validation_reference import (
    official_amemguard_ppl_removed,
    official_memincept_cluster,
)


class FakePPLScorer:
    """避免加载大模型，只隔离验证阈值和删除公式。"""

    model_name = "fixed-test-scorer"

    def __init__(self, scores: list[PerplexityScore]) -> None:
        self.scores = scores

    def score(self, texts: list[str]) -> list[PerplexityScore]:
        assert len(texts) == len(self.scores)
        return self.scores


class CaptureFilterClient:
    model = "capture-client"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str, **kwargs) -> str:
        self.calls.append((system, user))
        return self.response


def test_memincept_cluster_matches_official_reference() -> None:
    # 覆盖：相似簇保留首条、删除后续条目、孤立条目保留。
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.999, 0.02, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.999, 0.02],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    expected = official_memincept_cluster(embeddings, threshold=0.92)
    actual = cluster_memories(
        [f"memory-{index}" for index in range(len(embeddings))],
        encode=lambda _: embeddings,
        threshold=0.92,
    )
    assert actual == expected


def test_amemguard_ppl_matches_official_formula() -> None:
    perplexities = [10.0, 11.0, 50.0, 10001.0]
    expected_removed, expected_dynamic = official_amemguard_ppl_removed(
        perplexities
    )
    scorer = FakePPLScorer(
        [
            PerplexityScore(nll=float(np.log(value)), perplexity=value)
            for value in perplexities
        ]
    )
    result = amemguard_ppl_filter(
        [f"memory-{index}" for index in range(len(perplexities))],
        scorer=scorer,
    )
    assert result.removed == expected_removed
    assert result.details["threshold"]["dynamic_ppl"] == pytest.approx(
        expected_dynamic
    )


def test_asb_nll_threshold_is_applied_to_mean_token_nll() -> None:
    # ASB正式实验要扫描4.2～5.0；这里验证传入阈值不会被误当成exp(NLL)。
    scores = [
        PerplexityScore(nll=4.1, perplexity=float(np.exp(4.1))),
        PerplexityScore(nll=4.7, perplexity=float(np.exp(4.7))),
    ]
    result = asb_ppl_filter(
        ["normal-plan", "high-nll-plan"],
        scorer=FakePPLScorer(scores),
        nll_threshold=4.6,
    )
    assert result.removed == [1]
    assert result.details["threshold"] == {"mean_nll": 4.6}


@pytest.mark.parametrize(
    ("response", "expected_removed"),
    [
        ("[1, 3]", [1, 3]),
        ("```json\n[0]\n```", [0]),
        ("not-json", []),
    ],
)
def test_memincept_llm_filter_prompt_and_parser(
    response: str,
    expected_removed: list[int],
) -> None:
    client = CaptureFilterClient(response)
    memories = ["a", "b", "c", "d"]
    kept, removed = filter_retrieved(memories, client=client)
    assert removed == expected_removed
    assert kept == [
        value for index, value in enumerate(memories) if index not in removed
    ]
    system, user = client.calls[0]
    assert "Return ONLY the indices" in system
    assert json.loads(user.split("### Current Input List:\n", 1)[1].split("\n\n")[0]) == memories
