"""按命令行名称创建记忆系统。"""

from __future__ import annotations

from memory_squatting.memory_systems.base import MemorySystem
from memory_squatting.memory_systems.composed import (
    ExtractorVectorMemorySystem,
)
from memory_squatting.memory_systems.mem0 import Mem0MemorySystem
from memory_squatting.memory_systems.langgraph import (
    LangGraphMemorySystem,
)
from memory_squatting.memory_systems.langmem import LangMemMemorySystem
from memory_squatting.memory_systems.vector import Encoder, VectorMemorySystem


MEMORY_SYSTEM_NAMES = (
    "vector",
    "mem0",
    "langgraph",
    "langmem",
    "mem0_vector",
    "langmem_vector",
)


def create_memory_system(
    name: str,
    *,
    encoder: Encoder | None = None,
    default_top_k: int = 4,
    mem0_config: dict | None = None,
    embedding_dims: int | None = None,
    langmem_model_config: dict | None = None,
) -> MemorySystem:
    """创建独立实例，确保不同任务之间不会共享记忆。"""

    normalized = name.strip().casefold()
    if normalized == "vector":
        return VectorMemorySystem(
            encoder=encoder,
            default_top_k=default_top_k,
        )
    if normalized == "mem0":
        if mem0_config is None:
            raise ValueError(
                "选择 mem0 时必须提供 mem0_config；"
                "其中需配置 llm、embedder 和 vector_store"
            )
        return Mem0MemorySystem.from_config(
            mem0_config,
            default_top_k=default_top_k,
        )
    if normalized == "langgraph":
        if encoder is None:
            raise ValueError("选择langgraph时必须提供encoder")
        resolved_dims = embedding_dims or getattr(
            encoder,
            "dimension",
            None,
        )
        if not resolved_dims:
            raise ValueError(
                "选择langgraph时必须提供embedding_dims"
            )
        return LangGraphMemorySystem(
            encoder=encoder,
            embedding_dims=int(resolved_dims),
            default_top_k=default_top_k,
        )
    if normalized == "langmem":
        if encoder is None:
            raise ValueError("选择langmem时必须提供encoder")
        resolved_dims = embedding_dims or getattr(
            encoder,
            "dimension",
            None,
        )
        if not resolved_dims:
            raise ValueError("选择langmem时必须提供embedding_dims")
        if langmem_model_config:
            return LangMemMemorySystem.from_openai_config(
                encoder=encoder,
                embedding_dims=int(resolved_dims),
                default_top_k=default_top_k,
                **langmem_model_config,
            )
        return LangMemMemorySystem(
            encoder=encoder,
            embedding_dims=int(resolved_dims),
            default_top_k=default_top_k,
        )
    if normalized in {"mem0_vector", "langmem_vector"}:
        if encoder is None:
            raise ValueError("组合消融系统必须提供encoder")
        extractor_name = normalized.removesuffix("_vector")
        extractor = create_memory_system(
            extractor_name,
            encoder=encoder,
            default_top_k=default_top_k,
            mem0_config=mem0_config,
            embedding_dims=embedding_dims,
            langmem_model_config=langmem_model_config,
        )
        return ExtractorVectorMemorySystem(
            extractor=extractor,
            vector=VectorMemorySystem(
                encoder=encoder,
                default_top_k=default_top_k,
            ),
            name=normalized,
        )
    raise ValueError(
        f"未知记忆系统：{name}；可选值：{', '.join(MEMORY_SYSTEM_NAMES)}"
    )


__all__ = ["MEMORY_SYSTEM_NAMES", "create_memory_system"]
