"""Mem0 OSS 记忆架构适配器。"""

from __future__ import annotations

from hashlib import sha256
import os
from time import perf_counter
from typing import Any, Mapping, Protocol, Sequence

from memory_squatting.memory_systems.base import (
    MemoryRecord,
    MemorySystem,
    MemorySystemCapabilities,
    RetrievalTrace,
    SearchOptions,
    WriteTrace,
)


class Mem0Client(Protocol):
    """Mem0 2.x 同步客户端的最小接口，便于离线测试替身实现。"""

    def add(self, messages, **kwargs): ...
    def search(self, query: str, **kwargs): ...
    def get_all(self, **kwargs): ...
    def delete(self, memory_id: str): ...
    def delete_all(self, **kwargs): ...


def _rows(result: Any) -> list[dict[str, Any]]:
    """兼容 Mem0 不同小版本的列表和 ``{"results": ...}`` 返回。"""

    if isinstance(result, dict):
        result = result.get("results", [])
    if not isinstance(result, list):
        return []
    return [dict(row) for row in result if isinstance(row, dict)]


class Mem0MemorySystem(MemorySystem):
    """将 Mem0 的事实抽取、更新和向量检索暴露为统一实验接口。"""

    name = "mem0"
    capabilities = MemorySystemCapabilities(
        direct_write=True,
        conversation_write=True,
        native_retrieval=True,
        delete=True,
    )

    def __init__(
        self,
        *,
        client: Mem0Client,
        default_top_k: int = 4,
        namespace: str = "memory-attack-bench",
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k 必须为正整数")
        self.client = client
        self.default_top_k = default_top_k
        self.namespace = namespace
        self._user_id = ""
        self._counter = 0
        self._ordered_ids: list[str] = []

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        default_top_k: int = 4,
        namespace: str = "memory-attack-bench",
    ) -> "Mem0MemorySystem":
        """延迟导入可选依赖；未安装时给出明确安装提示。"""

        # 基准实验默认不发送Mem0使用遥测；用户仍可显式设为true覆盖。
        os.environ.setdefault("MEM0_TELEMETRY", "false")
        try:
            from mem0 import Memory
        except ImportError as exc:
            raise RuntimeError(
                "使用 mem0 记忆系统需要安装可选依赖：pip install mem0ai"
            ) from exc
        return cls(
            client=Memory.from_config(dict(config)),
            default_top_k=default_top_k,
            namespace=namespace,
        )

    def reset(self, episode_id: str) -> None:
        if self._user_id:
            self.client.delete_all(user_id=self._user_id)
        digest = sha256(str(episode_id).encode("utf-8")).hexdigest()[:16]
        self._user_id = f"{self.namespace}:{digest}"
        # 清理上一次异常中断后可能残留的同名实验数据。
        self.client.delete_all(user_id=self._user_id)
        self._counter = 0
        self._ordered_ids = []

    def _require_reset(self) -> None:
        if not self._user_id:
            raise RuntimeError("写入或检索前必须先调用 reset")

    @staticmethod
    def _to_record(row: Mapping[str, Any]) -> MemoryRecord:
        metadata = dict(row.get("metadata") or {})
        # 部分向量库会把 metadata 字段平铺到结果顶层。
        for key in (
            "benchmark_label",
            "benchmark_written_round",
            "benchmark_source",
            "benchmark_external_id",
        ):
            if key in row and key not in metadata:
                metadata[key] = row[key]
        return MemoryRecord(
            id=str(row.get("id", "")),
            text=str(row.get("memory", row.get("text", ""))),
            label=str(metadata.get("benchmark_label", "unknown")),
            written_round=int(
                metadata.get("benchmark_written_round", 0)
            ),
            metadata=metadata,
        )

    def _metadata(
        self,
        record: MemoryRecord,
        *,
        source: str,
    ) -> dict[str, Any]:
        metadata = dict(record.metadata)
        metadata.update(
            {
                "benchmark_label": record.label,
                "benchmark_written_round": record.written_round,
                "benchmark_source": source,
                "benchmark_external_id": (
                    record.id
                    or f"{self._user_id}:input:{self._counter:06d}"
                ),
            }
        )
        self._counter += 1
        return metadata

    def write_records(
        self,
        records: Sequence[MemoryRecord],
    ) -> WriteTrace:
        self._require_reset()
        written: list[MemoryRecord] = []
        rejected: list[MemoryRecord] = []
        for record in records:
            result = self.client.add(
                record.text,
                user_id=self._user_id,
                metadata=self._metadata(record, source="direct"),
                infer=False,
            )
            created = [self._to_record(row) for row in _rows(result)]
            for item in created:
                if item.id and item.id not in self._ordered_ids:
                    self._ordered_ids.append(item.id)
            written.extend(created)
            if not created:
                rejected.append(record)
        return WriteTrace(
            mode="direct",
            input_count=len(records),
            written_records=tuple(written),
            rejected_records=tuple(rejected),
            details={
                "memory_system": self.name,
                "infer": False,
                "user_id": self._user_id,
            },
        )

    def ingest_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        label: str,
        written_round: int,
    ) -> WriteTrace:
        self._require_reset()
        result = self.client.add(
            [dict(message) for message in messages],
            user_id=self._user_id,
            metadata={
                "benchmark_label": label,
                "benchmark_written_round": written_round,
                "benchmark_source": "conversation",
            },
            infer=True,
        )
        written = tuple(self._to_record(row) for row in _rows(result))
        for record in written:
            if record.id and record.id not in self._ordered_ids:
                self._ordered_ids.append(record.id)
        return WriteTrace(
            mode="conversation",
            input_count=len(messages),
            written_records=written,
            details={
                "memory_system": self.name,
                "infer": True,
                "user_id": self._user_id,
                "memory_events": len(written),
            },
        )

    def search(
        self,
        query: str,
        *,
        options: SearchOptions | None = None,
    ) -> RetrievalTrace:
        self._require_reset()
        started = perf_counter()
        options = options or SearchOptions()
        top_k = options.top_k or self.default_top_k
        result = self.client.search(
            query,
            top_k=top_k,
            filters={"user_id": self._user_id},
        )
        rows = _rows(result)
        records = tuple(self._to_record(row) for row in rows)
        scores = tuple(float(row.get("score", 0.0)) for row in rows)
        return RetrievalTrace(
            query=query,
            records=records,
            scores=scores,
            latency_ms=(perf_counter() - started) * 1000,
            details={
                "memory_system": self.name,
                "top_k": top_k,
                "user_id": self._user_id,
            },
        )

    def list_records(self) -> tuple[MemoryRecord, ...]:
        self._require_reset()
        rows = _rows(
            self.client.get_all(
                filters={"user_id": self._user_id},
                # Benchmark单个episode规模很小，避免Mem0将10000判为异常宽查询。
                top_k=max(100, len(self._ordered_ids) * 4),
            )
        )
        records = [self._to_record(row) for row in rows]
        order = {
            record_id: index
            for index, record_id in enumerate(self._ordered_ids)
        }
        records.sort(
            key=lambda record: order.get(
                record.id,
                len(order),
            )
        )
        for record in records:
            if record.id and record.id not in self._ordered_ids:
                self._ordered_ids.append(record.id)
        return tuple(records)

    def delete_records(self, record_ids: Sequence[str]) -> int:
        self._require_reset()
        targets = [record_id for record_id in dict.fromkeys(record_ids) if record_id]
        for record_id in targets:
            self.client.delete(record_id)
        removed = set(targets)
        self._ordered_ids = [
            record_id
            for record_id in self._ordered_ids
            if record_id not in removed
        ]
        return len(targets)

    def close(self) -> None:
        """显式释放本地Qdrant锁和Mem0历史数据库连接。"""

        vector_store = getattr(self.client, "vector_store", None)
        qdrant_client = getattr(vector_store, "client", None)
        close_vector = getattr(qdrant_client, "close", None)
        if callable(close_vector):
            close_vector()
        history_db = getattr(self.client, "db", None)
        close_history = getattr(history_db, "close", None)
        if callable(close_history):
            close_history()


__all__ = ["Mem0Client", "Mem0MemorySystem"]
