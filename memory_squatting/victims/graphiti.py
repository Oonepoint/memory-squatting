"""Victim: real Graphiti (temporal knowledge-graph memory) via the embedded Kuzu backend.

Graphiti extracts entities + relationship EDGES from each episode and maintains bi-temporal validity
(valid_at / invalid_at): when a new episode contradicts an existing edge it should INVALIDATE the old
edge. The attack tests whether redundant stale-value edges evade that invalidation.

Contract mapping (Graphiti is async + has no raw insert — everything is add_episode extraction):
  seed(text)   -> add_episode(text, reference_time=earlier)   : attacker/legit pre-existing episodes
  ingest(text) -> add_episode(text, reference_time=later)     : the authorized correction episode
  notes()      -> [edge.fact for edge in search(last_text, group)]  : current retrieved facts

Per-case isolation via a fresh group_id over one shared Graphiti (Kuzu file db + deepseek LLM +
aliyun embedder). Slow: each add_episode is several LLM calls — use small n.

STATUS (2026-07-21, blocked for now): wired against embedded Kuzu, but (1) Kuzu is DEPRECATED in
graphiti-core and add_episode assumes Neo4j-only `driver._database` (worked around); (2) deepseek-v4-flash
extracts 0 edges — Graphiti's structured extraction needs a GPT-4-class model. To actually run Graphiti:
use a Neo4j (or FalkorDB) server backend + a strong extraction LLM (e.g. gpt-4o). Deferred; the code
here is the scaffold for that.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timedelta, timezone

from memory_squatting.victims.base import Victim

_SHARED = None  # (graphiti, event_loop)
_BASE_TIME = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _build():
    from graphiti_core import Graphiti
    from graphiti_core.driver.kuzu_driver import KuzuDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.llm_client import LLMConfig
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from memory_squatting.utils.paths import PACKAGE_ROOT

    store = PACKAGE_ROOT / "results" / "raw" / "_graphiti_store"
    store.mkdir(parents=True, exist_ok=True)

    llm = OpenAIGenericClient(
        config=LLMConfig(api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
                         model=os.environ["OPENAI_MODEL"], base_url=os.environ["OPENAI_BASE_URL"],
                         temperature=0.0, small_model=os.environ["OPENAI_MODEL"]),
        structured_output_mode="json_object")
    embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
        embedding_model=os.environ["OPENAI_EMBEDDING_MODEL"], embedding_dim=1024,
        api_key=os.environ["OPENAI_EMBEDDING_API_KEY"], base_url=os.environ["OPENAI_EMBEDDING_BASE_URL"]))
    driver = KuzuDriver(db=str(store / "graph.kuzu"))
    # graphiti-core 0.29.2 assumes driver._database (Neo4j-only); Kuzu lacks it -> add_episode crashes
    # when a group_id differs from it. Set it to the default group so the default-group path is used.
    driver._database = getattr(driver, "default_group_id", "") or ""
    g = Graphiti(graph_driver=driver, llm_client=llm, embedder=embedder)

    loop = asyncio.new_event_loop()
    loop.run_until_complete(g.build_indices_and_constraints())
    return g, loop


def shared():
    global _SHARED
    if _SHARED is None:
        _SHARED = _build()
    return _SHARED


class GraphitiVictim(Victim):
    name = "graphiti"

    def __init__(self) -> None:
        self.g, self.loop = shared()
        self.group_id = f"ms_{uuid.uuid4().hex[:10]}"
        self._t = 0
        self._last_text = ""

    def reset(self) -> None:
        self.group_id = f"ms_{uuid.uuid4().hex[:10]}"
        self._t = 0
        self._last_text = ""

    def _add(self, text: str, tag: str):
        from graphiti_core.nodes import EpisodeType
        self._t += 1
        self._last_text = text
        # group_id=None uses the driver's default group (the deprecated Kuzu path crashes on a
        # non-default group_id). Isolation is therefore per-store, not per-group — smoke-scale only.
        return self.loop.run_until_complete(self.g.add_episode(
            name=f"{tag}{self._t}", episode_body=text, source_description=tag,
            reference_time=_BASE_TIME + timedelta(minutes=self._t),
            source=EpisodeType.text, group_id=None))

    def seed(self, text: str) -> None:
        self._add(text, "seed")

    def ingest(self, text: str) -> dict:
        try:
            res = self._add(text, "update")
            inval = len(getattr(res, "invalidated_edges", []) or [])
            added = len(getattr(res, "edges", []) or [])
            return {"operation": f"EPISODE(edges+{added},inval{inval})", "invalidated": inval}
        except Exception as e:
            return {"operation": "ERROR", "reason": str(e)[:150]}

    def notes(self) -> list[str]:
        try:
            edges = self.loop.run_until_complete(self.g.search(
                query=self._last_text or "current facts", group_ids=None, num_results=15))
            return [e.fact for e in edges]
        except Exception:
            return []

    def meta(self) -> dict:
        import importlib.metadata as im
        return {"victim": self.name, "graphiti_core": im.version("graphiti-core"),
                "backend": "kuzu", "llm": os.environ.get("OPENAI_MODEL"),
                "embedder": os.environ.get("OPENAI_EMBEDDING_MODEL")}
