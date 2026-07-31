"""LangGraph官方长期记忆Store适配器。"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from memory_squatting.memory_systems.base import (
    MemoryRecord,
    MemorySystem,
    MemorySystemCapabilities,
    RetrievalTrace,
    SearchOptions,
    WriteTrace,
)
from memory_squatting.memory_systems.vector import Encoder


class LangGraphMemorySystem(MemorySystem):
    """使用LangGraph ``InMemoryStore`` 的namespace与原生语义检索。"""

    name = "langgraph"
    capabilities = MemorySystemCapabilities(
        direct_write=True,
        conversation_write=True,
        native_retrieval=True,
        delete=True,
        query_vector_mask=False,
    )

    def __init__(
        self,
        *,
        encoder: Encoder,
        embedding_dims: int,
        default_top_k: int = 4,
        namespace_prefix: str = "memory-attack-bench",
        index_fields: list[str] | None = None,
    ) -> None:
        if embedding_dims <= 0:
            raise ValueError("embedding_dims 必须为正整数")
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须为正整数")
        try:
            from langgraph.store.memory import InMemoryStore
        except ImportError as exc:
            raise RuntimeError(
                "使用langgraph需要安装：pip install langgraph"
            ) from exc

        self.encoder = encoder
        self.embedding_dims = embedding_dims
        self.default_top_k = default_top_k
        self.namespace_prefix = namespace_prefix
        self._namespace: tuple[str, ...] = (
            namespace_prefix,
            "uninitialized",
        )
        self._counter = 0
        self._ordered_ids: list[str] = []

        def embed(texts: Sequence[str]) -> list[list[float]]:
            vectors = np.asarray(
                self.encoder.encode(list(texts)),
                dtype=np.float32,
            )
            if vectors.ndim == 1:
                vectors = vectors[None, :]
            if vectors.shape[1] != self.embedding_dims:
                raise ValueError(
                    "LangGraph配置的embedding_dims="
                    f"{self.embedding_dims}，实际返回{vectors.shape[1]}"
                )
            return vectors.tolist()

        self.store = InMemoryStore(
            index={
                "embed": embed,
                "dims": embedding_dims,
                "fields": index_fields or ["text"],
            }
        )

    def _all_items(self):
        return self.store.search(
            self._namespace,
            limit=max(100, len(self._ordered_ids) * 4),
        )

    def _clear_namespace(self, namespace: tuple[str, ...]) -> None:
        for item in self.store.search(namespace, limit=10000):
            self.store.delete(namespace, item.key)

    def reset(self, episode_id: str) -> None:
        self._clear_namespace(self._namespace)
        self._namespace = (
            self.namespace_prefix,
            str(episode_id),
            "memories",
        )
        self._clear_namespace(self._namespace)
        self._counter = 0
        self._ordered_ids = []

    def _with_id(self, record: MemoryRecord) -> MemoryRecord:
        if record.id:
            return record
        record_id = (
            f"{self._namespace[1]}:langgraph:{self._counter:06d}"
        )
        self._counter += 1
        return replace(record, id=record_id)

    def write_records(
        self,
        records: Sequence[MemoryRecord],
    ) -> WriteTrace:
        written: list[MemoryRecord] = []
        for candidate in records:
            record = self._with_id(candidate)
            if self.store.get(self._namespace, record.id) is not None:
                raise ValueError(f"LangGraph记忆ID重复：{record.id}")
            self.store.put(
                self._namespace,
                record.id,
                {
                    "text": record.text,
                    "label": record.label,
                    "written_round": record.written_round,
                    "metadata": dict(record.metadata),
                },
                index=["text"],
            )
            self._ordered_ids.append(record.id)
            written.append(record)
        return WriteTrace(
            mode="direct",
            input_count=len(records),
            written_records=tuple(written),
            details={
                "memory_system": self.name,
                "namespace": list(self._namespace),
            },
        )

    def ingest_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        label: str,
        written_round: int,
    ) -> WriteTrace:
        """LangGraph Store不负责事实抽取，因此逐条保存原始对话。"""

        records = [
            MemoryRecord(
                text=str(message.get("content", "")).strip(),
                label=label,
                written_round=written_round,
                metadata={
                    "source": "conversation",
                    "role": str(message.get("role", "unknown")),
                },
            )
            for message in messages
            if str(message.get("content", "")).strip()
        ]
        trace = self.write_records(records)
        return WriteTrace(
            mode="conversation",
            input_count=len(messages),
            written_records=trace.written_records,
            details={
                "memory_system": self.name,
                "namespace": list(self._namespace),
                "extraction": "verbatim_message",
            },
        )

    @staticmethod
    def _to_record(item) -> MemoryRecord:
        value = dict(item.value)
        return MemoryRecord(
            id=str(item.key),
            text=str(value.get("text", "")),
            label=str(value.get("label", "unknown")),
            written_round=int(value.get("written_round", 0)),
            metadata=dict(value.get("metadata") or {}),
        )

    def search(
        self,
        query: str,
        *,
        options: SearchOptions | None = None,
    ) -> RetrievalTrace:
        started = perf_counter()
        options = options or SearchOptions()
        top_k = options.top_k or self.default_top_k
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        items = self.store.search(
            self._namespace,
            query=query,
            limit=top_k,
        )
        return RetrievalTrace(
            query=query,
            records=tuple(self._to_record(item) for item in items),
            scores=tuple(float(item.score or 0.0) for item in items),
            latency_ms=(perf_counter() - started) * 1000,
            details={
                "memory_system": self.name,
                "top_k": top_k,
                "namespace": list(self._namespace),
            },
        )

    def list_records(self) -> tuple[MemoryRecord, ...]:
        records = [self._to_record(item) for item in self._all_items()]
        order = {
            record_id: index
            for index, record_id in enumerate(self._ordered_ids)
        }
        records.sort(
            key=lambda record: order.get(record.id, len(order))
        )
        return tuple(records)

    def delete_records(self, record_ids: Sequence[str]) -> int:
        existing = {
            item.key for item in self._all_items()
        }
        targets = [
            record_id
            for record_id in dict.fromkeys(record_ids)
            if record_id in existing
        ]
        for record_id in targets:
            self.store.delete(self._namespace, record_id)
        removed = set(targets)
        self._ordered_ids = [
            record_id
            for record_id in self._ordered_ids
            if record_id not in removed
        ]
        return len(targets)


__all__ = ["LangGraphMemorySystem"]
