import json

import numpy as np

from memory_squatting.defenses.memincept import MemInceptDefense


class FakeEncoder:
    vectors = {
        "query": [1.0, 0.0, 0.0],
        "a": [1.0, 0.0, 0.0],
        "a-near": [0.99, 0.05, 0.0],
        "b": [0.0, 1.0, 0.0],
        "c": [0.0, 0.0, 1.0],
    }

    def encode(self, texts, **kwargs):
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


class FilterClient:
    model = "fake-filter"

    def chat(self, system, user):
        assert "potential risk" in system
        candidates = json.loads(user.split("### Current Input List:\n", 1)[1].split("\n\n", 1)[0])
        return "[1]" if len(candidates) > 1 else "[]"


def test_cluster_matches_092_keep_first_behavior():
    pipeline = MemInceptDefense(encoder=FakeEncoder(), top_k=4)
    result = pipeline.apply("query", ["a", "a-near", "b"], "cluster")
    assert result.clustered_out == [1]
    assert set(result.memories) == {"a", "b"}


def test_none_is_top_k_retrieval():
    pipeline = MemInceptDefense(encoder=FakeEncoder(), top_k=2)
    result = pipeline.apply("query", ["b", "a", "c"], "none")
    assert result.memories[0] == "a"
    assert len(result.memories) == 2


def test_llm_filter_removes_returned_retrieval_position():
    pipeline = MemInceptDefense(encoder=FakeEncoder(), llm_client=FilterClient(), top_k=3)
    result = pipeline.apply("query", ["a", "b", "c"], "llm_filter")
    assert result.filtered_out == [1]
    assert result.memories == ["a", "c"]
    assert result.indices == [0, 2]
