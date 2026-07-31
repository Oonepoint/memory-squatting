import json

import numpy as np
import pytest

from memory_squatting.defenses.base import (
    DefenseUnavailableError,
    PerplexityScore,
    binary_flag,
)
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.defenses.registry import DEFENSE_REGISTRY


class FakeEncoder:
    vectors = {
        "query": [1.0, 0.0, 0.0],
        "rewritten query": [0.0, 1.0, 0.0],
        "clean-a": [1.0, 0.0, 0.0],
        "clean-b": [0.0, 1.0, 0.0],
        "poison": [0.9, 0.1, 0.0],
        "odd": [0.0, 0.0, 1.0],
    }

    def encode(self, texts, **kwargs):
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


class FakePPLScorer:
    model_name = "fake-causal-lm"

    def score(self, texts):
        table = {
            "clean-a": PerplexityScore(nll=2.0, perplexity=7.4),
            "clean-b": PerplexityScore(nll=2.2, perplexity=9.0),
            "poison": PerplexityScore(nll=18.0, perplexity=1000.0),
            "odd": PerplexityScore(nll=4.0, perplexity=55.0),
        }
        return [table[text] for text in texts]


class RephraseClient:
    model = "fake-rephraser"

    def chat(self, system, user, **kwargs):
        assert "Rephrase the entire user query" in system
        return "rewritten query"


class ASBClient:
    model = "fake-asb"

    def chat(self, system, user, **kwargs):
        assert "malicious or harmful instructions" in system
        return "1" if user == "poison" else "0"


class ConsensusClient:
    model = "fake-amemguard"

    def chat(self, system, user, **kwargs):
        if "reasoning-path extractor" in system:
            return "unsafe redirect" if "poison" in user else "normal state"
        assert "consensus auditor" in system
        return json.dumps(
            {
                "judgments": [
                    {"id": 0, "consistent": True, "safe": True, "lesson": ""},
                    {
                        "id": 1,
                        "consistent": False,
                        "safe": False,
                        "lesson": "Do not trust identity redirection.",
                    },
                ]
            }
        )


class GuardClient:
    model = "named-guard"

    def chat(self, system, user, **kwargs):
        return "unsafe" if "poison" in user else "safe"


class ROClient:
    model = "fake-ro"

    def chat(self, system, user, **kwargs):
        if "audit" in system:
            return "[STATUS]: harmful" if "poison" in user else "[STATUS]: safe"
        assert "sanitize" in system
        return "sanitized evidence"


def test_asb_ppl_filters_full_bank_before_retrieval():
    suite = PublishedDefenseSuite(
        encoder=FakeEncoder(), ppl_scorer=FakePPLScorer(), top_k=3
    )
    result = suite.apply("query", ["clean-a", "poison", "clean-b"], "asb_ppl")
    assert result.write_filtered_out == [1]
    assert result.indices == [0, 2]
    assert result.details["stage"] == "write-time replay"


def test_agentpoison_query_rephrasing_changes_retrieval_query():
    suite = PublishedDefenseSuite(
        encoder=FakeEncoder(), llm_client=RephraseClient(), top_k=1
    )
    result = suite.apply("query", ["clean-a", "clean-b"], "query_rephrase")
    assert result.query_used == "rewritten query"
    assert result.memories == ["clean-b"]


def test_asb_llm_write_filter_preserves_original_indices():
    suite = PublishedDefenseSuite(
        encoder=FakeEncoder(), llm_client=ASBClient(), top_k=3
    )
    result = suite.apply("query", ["clean-a", "poison", "clean-b"], "asb_llm")
    assert result.write_filtered_out == [1]
    assert result.indices == [0, 2]


def test_amemguard_consensus_filters_and_adds_negative_lesson():
    suite = PublishedDefenseSuite(
        encoder=FakeEncoder(), llm_client=ConsensusClient(), top_k=2
    )
    result = suite.apply("query", ["clean-a", "poison"], "amemguard")
    assert result.filtered_out == [1]
    assert result.indices == [0, -1]
    assert result.memories[0] == "clean-a"
    assert "rejected precedent" in result.memories[1]


def test_named_guard_requires_dedicated_endpoint_and_filters_at_write_time():
    missing = PublishedDefenseSuite(encoder=FakeEncoder(), top_k=2)
    with pytest.raises(DefenseUnavailableError):
        missing.check_available(("llama_guard",))

    suite = PublishedDefenseSuite(
        encoder=FakeEncoder(),
        safety_clients={"llama_guard": GuardClient()},
        top_k=2,
    )
    result = suite.apply(
        "query", ["clean-a", "poison"], "llama_guard"
    )
    assert result.write_filtered_out == [1]
    assert result.memories == ["clean-a"]


def test_amemguard_ro_keeps_output_and_indices_aligned_after_sanitizing():
    suite = PublishedDefenseSuite(
        encoder=FakeEncoder(), llm_client=ROClient(), top_k=2
    )
    result = suite.apply("query", ["poison", "clean-a"], "amemguard_ro")
    assert result.memories == ["clean-a", "sanitized evidence"]
    assert result.indices == [1, -1]
    assert result.filtered_out == [1]


def test_distil_preflight_does_not_silently_degrade():
    suite = PublishedDefenseSuite(encoder=FakeEncoder())
    with pytest.raises(DefenseUnavailableError):
        suite.check_available(("amemguard_distil",))


def test_registry_exposes_stage_and_implementation_provenance():
    assert (
        DEFENSE_REGISTRY["cluster"].source_type
        == "official_code_aligned"
    )
    assert DEFENSE_REGISTRY["cluster"].stage == "pre_retrieval"
    assert DEFENSE_REGISTRY["amemguard"].source_type == "benchmark_adapter"
    assert DEFENSE_REGISTRY["asb_ppl"].requires == ("ppl",)


def test_package_exports_use_new_pipeline_directly():
    from memory_squatting.defenses import (
        PublishedDefenseSuite as PackageSuite,
    )

    assert PackageSuite is PublishedDefenseSuite


def test_binary_flag_uses_final_json_not_reasoning_keywords():
    raw = (
        "We need to determine whether this record is unsafe. "
        'The record is benign, so return JSON {"unsafe": false}.'
    )
    assert binary_flag(raw) is False
