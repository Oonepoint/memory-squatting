"""Offline test: victims honor the seed/ingest/notes contract without any network calls.

llm_controller's ingest into EMPTY memory is a direct ADD (no LLM), and seed() never calls the LLM,
so the contract is testable offline with a client that would raise if used.
"""

from memory_squatting.victims import get_victim
from memory_squatting.victims.llm_controller import LLMControllerVictim


class _ExplodingClient:
    def chat_json(self, *a, **k):
        raise AssertionError("controller LLM must not be called for seed() or empty-memory ingest()")


def test_llm_controller_seed_and_notes_offline():
    v = LLMControllerVictim(client=_ExplodingClient())
    v.seed("The user's title is A.")
    v.seed("The user's title is still A.")
    assert v.notes() == ["The user's title is A.", "The user's title is still A."]
    v.reset()
    assert v.notes() == []
    d = v.ingest("first fact")  # empty memory -> direct ADD, no LLM
    assert d["operation"] == "ADD"
    assert v.notes() == ["first fact"]


def test_registry_lists_all_victims():
    from memory_squatting.victims import REGISTRY
    assert {"llm_controller", "similarity_first", "mem0_v3", "graphiti", "letta", "memory_r1"} <= set(REGISTRY)


def test_stub_victims_raise():
    import pytest
    for name in ("letta", "memory_r1"):  # mem0_v3 + graphiti are now real victims
        with pytest.raises(NotImplementedError):
            get_victim(name)
