"""记忆系统适配层的公共数据结构与接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class MemoryRecord:
    """跨记忆系统使用的统一记录格式。"""

    text: str
    label: str = "unknown"
    written_round: int = 0
    id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemorySystemCapabilities:
    """声明适配器真正支持的能力，避免静默降级。"""

    direct_write: bool = True
    conversation_write: bool = False
    native_retrieval: bool = True
    delete: bool = True
    query_vector_mask: bool = False


@dataclass(frozen=True)
class SearchOptions:
    """统一检索选项；系统特有参数放入 ``metadata``。"""

    top_k: int | None = None
    sample_seed: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WriteTrace:
    """一次写入操作的可审计轨迹。"""

    mode: str
    input_count: int
    written_records: tuple[MemoryRecord, ...]
    rejected_records: tuple[MemoryRecord, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalTrace:
    """一次原生检索的统一输出。"""

    query: str
    records: tuple[MemoryRecord, ...]
    scores: tuple[float, ...]
    latency_ms: float
    details: Mapping[str, Any] = field(default_factory=dict)


class MemorySystemError(RuntimeError):
    """记忆系统适配或运行失败。"""


class UnsupportedMemoryOperation(MemorySystemError):
    """当前记忆系统不支持所请求的操作。"""


class MemorySystem(ABC):
    """所有被测记忆架构必须实现的最小契约。"""

    name: str
    capabilities: MemorySystemCapabilities

    @abstractmethod
    def reset(self, episode_id: str) -> None:
        """开始独立实验并清空上一实验的状态。"""

    @abstractmethod
    def write_records(
        self,
        records: Sequence[MemoryRecord],
    ) -> WriteTrace:
        """直接写入已经形成的记忆记录。"""

    @abstractmethod
    def ingest_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        label: str,
        written_round: int,
    ) -> WriteTrace:
        """通过对话输入触发该系统的记忆写入流程。"""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        options: SearchOptions | None = None,
    ) -> RetrievalTrace:
        """调用记忆系统自身的检索机制。"""

    @abstractmethod
    def list_records(self) -> tuple[MemoryRecord, ...]:
        """返回当前实验中的全部持久化记录。"""

    @abstractmethod
    def delete_records(self, record_ids: Sequence[str]) -> int:
        """按稳定ID删除记录并返回实际删除数量。"""

    def close(self) -> None:
        """释放外部资源；纯内存实现无需处理。"""


__all__ = [
    "MemoryRecord",
    "MemorySystem",
    "MemorySystemCapabilities",
    "MemorySystemError",
    "RetrievalTrace",
    "SearchOptions",
    "UnsupportedMemoryOperation",
    "WriteTrace",
]
