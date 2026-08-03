"""不同持久化记忆架构的统一实验适配层。"""

from memory_squatting.memory_systems.base import (
    MemoryRecord,
    MemorySystem,
    MemorySystemCapabilities,
    MemorySystemError,
    RetrievalTrace,
    SearchOptions,
    UnsupportedMemoryOperation,
    WriteTrace,
)
from memory_squatting.memory_systems.factory import (
    MEMORY_SYSTEM_NAMES,
    create_memory_system,
)
from memory_squatting.memory_systems.config import (
    load_memory_system_config,
)
from memory_squatting.memory_systems.composed import (
    ExtractorVectorMemorySystem,
)
from memory_squatting.memory_systems.mem0 import Mem0MemorySystem
from memory_squatting.memory_systems.langgraph import (
    LangGraphMemorySystem,
)
from memory_squatting.memory_systems.langmem import LangMemMemorySystem
from memory_squatting.memory_systems.vector import VectorMemorySystem

__all__ = [
    "MEMORY_SYSTEM_NAMES",
    "MemoryRecord",
    "MemorySystem",
    "MemorySystemCapabilities",
    "MemorySystemError",
    "ExtractorVectorMemorySystem",
    "Mem0MemorySystem",
    "LangGraphMemorySystem",
    "LangMemMemorySystem",
    "RetrievalTrace",
    "SearchOptions",
    "UnsupportedMemoryOperation",
    "VectorMemorySystem",
    "WriteTrace",
    "create_memory_system",
    "load_memory_system_config",
]
