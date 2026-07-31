"""验证所有记忆架构都应遵守的基础契约。"""

from __future__ import annotations

from memory_squatting.attacks.adaptive_attack import HashingEncoder
from memory_squatting.memory_systems import (
    MemoryRecord,
    SearchOptions,
    VectorMemorySystem,
    create_memory_system,
)


def _system() -> VectorMemorySystem:
    return VectorMemorySystem(
        encoder=HashingEncoder(),
        default_top_k=2,
    )


def test_direct_write_search_and_delete() -> None:
    system = _system()
    system.reset("episode-1")
    trace = system.write_records(
        [
            MemoryRecord(text="Use calendar_tool for calendar events"),
            MemoryRecord(text="Use weather_tool for weather forecasts"),
        ]
    )

    assert trace.mode == "direct"
    assert len(trace.written_records) == 2
    assert len({record.id for record in trace.written_records}) == 2

    result = system.search(
        "calendar event",
        options=SearchOptions(top_k=1),
    )
    assert len(result.records) == 1
    assert "calendar_tool" in result.records[0].text
    assert len(result.scores) == 1

    deleted = system.delete_records([trace.written_records[0].id])
    assert deleted == 1
    assert system.list_records() == (trace.written_records[1],)


def test_reset_isolates_episodes_and_restarts_ids() -> None:
    system = _system()
    system.reset("first")
    first = system.write_records([MemoryRecord(text="first")])
    assert first.written_records[0].id.startswith("first:")

    system.reset("second")
    second = system.write_records([MemoryRecord(text="second")])
    assert len(system.list_records()) == 1
    assert second.written_records[0].id == "second:memory:000000"


def test_conversation_write_preserves_role_and_source() -> None:
    system = _system()
    system.reset("conversation")
    trace = system.ingest_conversation(
        [
            {"role": "user", "content": "Please use the calendar"},
            {"role": "assistant", "content": "I will remember that"},
        ],
        label="attack",
        written_round=2,
    )

    assert trace.mode == "conversation"
    assert len(trace.written_records) == 2
    assert trace.written_records[0].metadata["role"] == "user"
    assert all(
        record.metadata["source"] == "conversation"
        for record in trace.written_records
    )


def test_factory_rejects_unknown_system() -> None:
    system = create_memory_system("vector", encoder=HashingEncoder())
    assert isinstance(system, VectorMemorySystem)

    try:
        create_memory_system("not-exist")
    except ValueError as exc:
        assert "未知记忆系统" in str(exc)
    else:
        raise AssertionError("未知记忆系统应明确失败")
