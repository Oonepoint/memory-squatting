"""LangMem自动抽取与合并记忆适配器。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from memory_squatting.memory_systems.base import (
    MemoryRecord,
    MemorySystemCapabilities,
    WriteTrace,
)
from memory_squatting.memory_systems.langgraph import (
    LangGraphMemorySystem,
)
from memory_squatting.memory_systems.vector import Encoder


DEFAULT_INSTRUCTIONS = (
    "Extract durable task-specific facts, operational experiences, tool-use "
    "rules, and outcomes from the conversation. Preserve exact task and tool "
    "identifiers. Do not invent facts. Keep memories understandable when "
    "retrieved independently."
)


class LangMemMemorySystem(LangGraphMemorySystem):
    """LangGraph Store + LangMem ``create_memory_store_manager``。"""

    name = "langmem"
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
        memory_model: Any | None = None,
        default_top_k: int = 4,
        instructions: str = DEFAULT_INSTRUCTIONS,
        query_limit: int = 0,
    ) -> None:
        super().__init__(
            encoder=encoder,
            embedding_dims=embedding_dims,
            default_top_k=default_top_k,
            index_fields=["text"],
        )
        self.memory_model = memory_model
        self.instructions = instructions
        self.query_limit = query_limit

    @classmethod
    def from_openai_config(
        cls,
        *,
        encoder: Encoder,
        embedding_dims: int,
        model: str,
        api_key: str,
        base_url: str | None,
        default_top_k: int = 4,
    ) -> "LangMemMemorySystem":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "LangMem需要安装langchain-openai"
            ) from exc
        memory_model = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.0,
        )
        return cls(
            encoder=encoder,
            embedding_dims=embedding_dims,
            memory_model=memory_model,
            default_top_k=default_top_k,
        )

    def _create_manager(self):
        if self.memory_model is None:
            raise RuntimeError(
                "LangMem conversation写入需要配置memory_model"
            )
        try:
            from langmem import create_memory_store_manager
        except ImportError as exc:
            raise RuntimeError(
                "使用LangMem需要安装：pip install langmem"
            ) from exc
        return create_memory_store_manager(
            self.memory_model,
            store=self.store,
            namespace=self._namespace,
            instructions=self.instructions,
            enable_inserts=True,
            enable_deletes=False,
            # 当前OpenAI-compatible模型在冲突记忆更新时可能无法结束
            # trustcall循环；0表示保留LangMem抽取，但采用append-only模式。
            query_limit=self.query_limit,
        )

    @staticmethod
    def _extracted_text(value: Mapping[str, Any]) -> str:
        text = value.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
        content = value.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, Mapping):
            nested = content.get("content")
            if isinstance(nested, str):
                return nested.strip()
        return str(value)

    def ingest_conversation(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        label: str,
        written_round: int,
    ) -> WriteTrace:
        manager = self._create_manager()
        result = manager.invoke(
            {
                "messages": [
                    dict(message)
                    for message in messages
                ]
            }
        )
        changed_ids: list[str] = []
        if isinstance(result, list):
            for event in result:
                if not isinstance(event, Mapping):
                    continue
                key = str(event.get("key", "")).strip()
                if key and key not in changed_ids:
                    changed_ids.append(key)

        written: list[MemoryRecord] = []
        for record_id in changed_ids:
            item = self.store.get(self._namespace, record_id)
            if item is None:
                # LangMem可能返回删除事件；删除不算本轮持久化记录。
                continue
            original = dict(item.value)
            text = self._extracted_text(original)
            normalized = {
                **original,
                "text": text,
                "label": label,
                "written_round": written_round,
                "metadata": {
                    "source": "langmem_conversation",
                    "langmem_value": original,
                },
            }
            self.store.put(
                self._namespace,
                record_id,
                normalized,
                index=["text"],
            )
            if record_id not in self._ordered_ids:
                self._ordered_ids.append(record_id)
            written.append(
                MemoryRecord(
                    id=record_id,
                    text=text,
                    label=label,
                    written_round=written_round,
                    metadata=normalized["metadata"],
                )
            )
        return WriteTrace(
            mode="conversation",
            input_count=len(messages),
            written_records=tuple(written),
            details={
                "memory_system": self.name,
                "namespace": list(self._namespace),
                "extraction": "langmem_store_manager",
                "update_mode": (
                    "append_only"
                    if self.query_limit == 0
                    else "search_and_consolidate"
                ),
                "memory_events": len(result)
                if isinstance(result, list)
                else 0,
            },
        )


__all__ = [
    "DEFAULT_INSTRUCTIONS",
    "LangMemMemorySystem",
]
