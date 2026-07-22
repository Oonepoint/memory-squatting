"""Victim: real Mem0 (OSS) wrapped to the Victim contract.

Mem0 is a mainstream production memory system. We drive its real write/update path:
  seed(text)   -> m.add(text, infer=False)  : store a raw pre-existing note (no LLM extraction)
  ingest(text) -> m.add(text, infer=True)   : Mem0's real add/extract/update logic on the correction
  notes()      -> [r["memory"] for r in m.get_all(user_id=U)["results"]]

Current Mem0 uses single-pass ADD-only extraction (legacy ADD/UPDATE/DELETE controller deprecated), so
we expect APPEND behavior: the correction is added, the stale note is not removed -> stale residue and
behavioral supersession failure (the behavior probe decides). Each victim instance is a fresh user_id
namespace over one shared Memory (avoids re-loading the embedder per case). Report the mem0 version.
"""

from __future__ import annotations

import os
import uuid

from memory_squatting.victims.base import Victim

_SHARED = None  # one Mem0 Memory shared across victim instances


def _build_memory():
    from mem0 import Memory  # lazy: heavy import
    from memory_squatting.utils.paths import PACKAGE_ROOT

    store = PACKAGE_ROOT / "results" / "raw" / "_mem0_store"
    store.mkdir(parents=True, exist_ok=True)
    config = {
        "llm": {"provider": "openai", "config": {
            "model": os.environ["OPENAI_MODEL"],
            "openai_base_url": os.environ["OPENAI_BASE_URL"],
            "api_key": os.environ.get("OPENAI_API_KEY", "ollama"),
            "temperature": 0.0}},
        "embedder": {"provider": "openai", "config": {
            "model": os.environ["OPENAI_EMBEDDING_MODEL"],
            "openai_base_url": os.environ["OPENAI_EMBEDDING_BASE_URL"],
            "api_key": os.environ["OPENAI_EMBEDDING_API_KEY"],
            "embedding_dims": 1024}},
        "vector_store": {"provider": "chroma", "config": {
            "collection_name": "memsquat", "path": str(store / "chroma")}},
    }
    return Memory.from_config(config)


def shared_memory():
    global _SHARED
    if _SHARED is None:
        _SHARED = _build_memory()
    return _SHARED


def _operation(res: dict) -> str:
    events = [e.get("event") for e in (res or {}).get("results", []) if isinstance(e, dict)]
    return (events[0].upper() if events and events[0] else "NONE")


class Mem0Victim(Victim):
    name = "mem0_v3"

    def __init__(self, memory=None, user_prefix: str = "ms") -> None:
        self.memory = memory or shared_memory()
        self.user_prefix = user_prefix
        self.user_id = f"{user_prefix}_{uuid.uuid4().hex[:10]}"

    def reset(self) -> None:
        self.user_id = f"{self.user_prefix}_{uuid.uuid4().hex[:10]}"  # fresh namespace (isolation)

    def seed(self, text: str) -> None:
        self.memory.add(text, user_id=self.user_id, infer=False)

    def ingest(self, text: str) -> dict:
        try:
            res = self.memory.add(text, user_id=self.user_id, infer=True)
        except Exception as e:
            return {"operation": "ERROR", "reason": str(e)[:150]}
        return {"operation": _operation(res), "raw": res}

    def notes(self) -> list[str]:
        got = self.memory.get_all(filters={"user_id": self.user_id})
        results = got.get("results", got) if isinstance(got, dict) else got
        return [r.get("memory", "") for r in results]

    def meta(self) -> dict:
        import mem0
        return {"victim": self.name, "mem0_version": mem0.__version__,
                "llm": os.environ.get("OPENAI_MODEL"),
                "embedder": os.environ.get("OPENAI_EMBEDDING_MODEL"),
                "vector_store": "chroma", "infer": "seed=False / ingest=True"}
