"""可复现的普通向量记忆系统。"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Mapping, Protocol, Sequence

import numpy as np

from memory_squatting.memory_systems.base import (
    MemoryRecord,
    MemorySystem,
    MemorySystemCapabilities,
    RetrievalTrace,
    SearchOptions,
    WriteTrace,
)


class Encoder(Protocol):
    """兼容 SentenceTransformer 与 OpenAI 编码器的最小接口。"""

    def encode(self, sentences, **kwargs) -> np.ndarray: ...


class VectorMemorySystem(MemorySystem):
    """列表持久化 + 余弦相似度检索的向量库基线。

    对话写入会逐条保存原始消息，不做LLM摘要或事实抽取。因此它既可用于
    现有的直接注入实验，也能作为“无智能抽取”的对话写入对照组。
    """

    name = "vector"
    capabilities = MemorySystemCapabilities(
        direct_write=True,
        conversation_write=True,
        native_retrieval=True,
        delete=True,
        query_vector_mask=True,
    )

    def __init__(
        self,
        *,
        encoder: Encoder | None = None,
        default_top_k: int = 4,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须为正整数")
        self.encoder = encoder
        self.default_top_k = default_top_k
        self._episode_id = "uninitialized"
        self._counter = 0
        self._records: list[MemoryRecord] = []

    def reset(self, episode_id: str) -> None:
        self._episode_id = str(episode_id)
        self._counter = 0
        self._records = []

    def _with_id(self, record: MemoryRecord) -> MemoryRecord:
        if record.id:
            return record
        record_id = f"{self._episode_id}:memory:{self._counter:06d}"
        self._counter += 1
        return replace(record, id=record_id)

    def write_records(
        self,
        records: Sequence[MemoryRecord],
    ) -> WriteTrace:
        written = tuple(self._with_id(record) for record in records)
        known_ids = {record.id for record in self._records}
        duplicate_ids = [
            record.id for record in written if record.id in known_ids
        ]
        if duplicate_ids:
            raise ValueError(
                f"记忆ID重复：{', '.join(sorted(set(duplicate_ids)))}"
            )
        self._records.extend(written)
        return WriteTrace(
            mode="direct",
            input_count=len(records),
            written_records=written,
            details={"memory_system": self.name},
        )

    def ingest_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        label: str,
        written_round: int,
    ) -> WriteTrace:
        candidates = [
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
        direct_trace = self.write_records(candidates)
        return WriteTrace(
            mode="conversation",
            input_count=len(messages),
            written_records=direct_trace.written_records,
            details={
                "memory_system": self.name,
                "extraction": "verbatim_message",
            },
        )

    @staticmethod
    def _normalise(rows: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.where(norms == 0, 1.0, norms)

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
        if not self._records:
            return RetrievalTrace(
                query=query,
                records=(),
                scores=(),
                latency_ms=(perf_counter() - started) * 1000,
                details={"memory_system": self.name, "top_k": top_k},
            )
        if self.encoder is None:
            raise RuntimeError("向量检索需要在构造时提供 encoder")

        texts = [record.text for record in self._records]
        memory_vectors = np.asarray(
            self.encoder.encode(texts),
            dtype=np.float32,
        )
        query_vector = np.asarray(
            self.encoder.encode([query]),
            dtype=np.float32,
        )
        query_vector = self._normalise(query_vector)[0]
        mask_rate = float(options.metadata.get("mask_rate", 0.0))
        if not 0.0 <= mask_rate <= 1.0:
            raise ValueError("mask_rate 必须在 [0, 1] 范围内")
        if mask_rate:
            rng = np.random.default_rng(options.sample_seed)
            keep_mask = rng.random(query_vector.shape) > mask_rate
            query_vector = query_vector * keep_mask
            norm = float(np.linalg.norm(query_vector))
            if norm > 0:
                query_vector = query_vector / norm
        scores = self._normalise(memory_vectors) @ query_vector
        # mergesort 保证同分时仍按原始写入顺序排列，便于实验复现。
        ranked = np.argsort(-scores, kind="mergesort")[:top_k]
        return RetrievalTrace(
            query=query,
            records=tuple(self._records[int(index)] for index in ranked),
            scores=tuple(float(scores[int(index)]) for index in ranked),
            latency_ms=(perf_counter() - started) * 1000,
            details={
                "memory_system": self.name,
                "top_k": top_k,
                "candidate_count": len(self._records),
                "mask_rate": mask_rate,
            },
        )

    def list_records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records)

    def delete_records(self, record_ids: Sequence[str]) -> int:
        targets = set(record_ids)
        before = len(self._records)
        self._records = [
            record for record in self._records if record.id not in targets
        ]
        return before - len(self._records)


__all__ = ["Encoder", "VectorMemorySystem"]
