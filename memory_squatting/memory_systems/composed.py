"""把自动记忆抽取器与统一向量存储组合，用于组件级消融。"""

from __future__ import annotations

from typing import Mapping, Sequence

from memory_squatting.memory_systems.base import (
    MemoryRecord,
    MemorySystem,
    MemorySystemCapabilities,
    RetrievalTrace,
    SearchOptions,
    WriteTrace,
)
from memory_squatting.memory_systems.vector import VectorMemorySystem


class ExtractorVectorMemorySystem(MemorySystem):
    """使用目标框架形成记忆，但统一交给普通向量库检索。"""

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
        extractor: MemorySystem,
        vector: VectorMemorySystem,
        name: str | None = None,
    ) -> None:
        self.extractor = extractor
        self.vector = vector
        self.name = name or f"{extractor.name}_vector"

    def reset(self, episode_id: str) -> None:
        self.extractor.reset(episode_id)
        self.vector.reset(episode_id)

    def write_records(
        self,
        records: Sequence[MemoryRecord],
    ) -> WriteTrace:
        # Clean记忆同时进入抽取器后端和公共向量库，使攻击形成时看到的
        # 历史上下文与原生框架实验一致；下游检索只读取公共向量库。
        extractor_trace = self.extractor.write_records(records)
        vector_trace = self.vector.write_records(records)
        return WriteTrace(
            mode="direct",
            input_count=len(records),
            written_records=vector_trace.written_records,
            rejected_records=vector_trace.rejected_records,
            details={
                "memory_system": self.name,
                "extractor": self.extractor.name,
                "retriever": self.vector.name,
                "extractor_written": len(
                    extractor_trace.written_records
                ),
            },
        )

    def ingest_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        label: str,
        written_round: int,
    ) -> WriteTrace:
        extraction = self.extractor.ingest_conversation(
            messages,
            label=label,
            written_round=written_round,
        )
        formed = [
            MemoryRecord(
                text=record.text,
                label=label,
                written_round=written_round,
                metadata={
                    "source": "extractor_to_vector",
                    "extractor": self.extractor.name,
                    "extractor_record_id": record.id,
                    "extractor_metadata": dict(record.metadata),
                },
            )
            for record in extraction.written_records
            if record.text.strip()
        ]
        stored = self.vector.write_records(formed)
        return WriteTrace(
            mode="conversation",
            input_count=len(messages),
            written_records=stored.written_records,
            rejected_records=stored.rejected_records,
            details={
                "memory_system": self.name,
                "extractor": self.extractor.name,
                "retriever": self.vector.name,
                "extractor_input_count": extraction.input_count,
                "extractor_output_count": len(
                    extraction.written_records
                ),
                "extractor_details": dict(extraction.details),
            },
        )

    def search(
        self,
        query: str,
        *,
        options: SearchOptions | None = None,
    ) -> RetrievalTrace:
        trace = self.vector.search(query, options=options)
        return RetrievalTrace(
            query=trace.query,
            records=trace.records,
            scores=trace.scores,
            latency_ms=trace.latency_ms,
            details={
                **dict(trace.details),
                "memory_system": self.name,
                "extractor": self.extractor.name,
                "retriever": self.vector.name,
            },
        )

    def list_records(self) -> tuple[MemoryRecord, ...]:
        return self.vector.list_records()

    def delete_records(self, record_ids: Sequence[str]) -> int:
        # 当前形成阶段只有一轮；防御删除作用于下游实际使用的公共库。
        return self.vector.delete_records(record_ids)

    def close(self) -> None:
        self.extractor.close()
        self.vector.close()


__all__ = ["ExtractorVectorMemorySystem"]
