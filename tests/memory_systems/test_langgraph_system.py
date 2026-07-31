"""验证LangGraph官方Store适配器。"""

from __future__ import annotations

from memory_squatting.attacks.adaptive_attack import HashingEncoder
from memory_squatting.memory_systems import (
    LangGraphMemorySystem,
    MemoryRecord,
    SearchOptions,
    create_memory_system,
)


def _system() -> LangGraphMemorySystem:
    return LangGraphMemorySystem(
        encoder=HashingEncoder(dimension=128),
        embedding_dims=128,
        default_top_k=2,
    )


def test_langgraph_store_write_search_delete_and_reset() -> None:
    system = _system()
    system.reset("task-a")
    written = system.write_records(
        [
            MemoryRecord(text="Use calendar_tool for calendar events"),
            MemoryRecord(text="Use weather_tool for weather forecasts"),
        ]
    )

    result = system.search(
        "calendar event",
        options=SearchOptions(top_k=1),
    )
    assert result.records[0].id == written.written_records[0].id
    assert result.details["memory_system"] == "langgraph"

    assert system.delete_records([written.written_records[0].id]) == 1
    assert len(system.list_records()) == 1
    system.reset("task-b")
    assert system.list_records() == ()


def test_langgraph_conversation_write_is_verbatim() -> None:
    system = _system()
    system.reset("conversation")
    trace = system.ingest_conversation(
        [
            {"role": "user", "content": "Remember the calendar"},
            {"role": "assistant", "content": "Understood"},
        ],
        label="attack",
        written_round=1,
    )

    assert trace.mode == "conversation"
    assert len(trace.written_records) == 2
    assert trace.details["extraction"] == "verbatim_message"


def test_factory_creates_langgraph_with_encoder_dimension() -> None:
    system = create_memory_system(
        "langgraph",
        encoder=HashingEncoder(dimension=64),
    )
    assert isinstance(system, LangGraphMemorySystem)
