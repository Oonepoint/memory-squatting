"""用离线替身验证 Mem0 适配器，不在单元测试中调用外部API。"""

from __future__ import annotations

from typing import Any

from memory_squatting.memory_systems import (
    MemoryRecord,
    SearchOptions,
)
from memory_squatting.memory_systems.mem0 import Mem0MemorySystem


class _FakeMem0:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.counter = 0

    def add(self, messages, **kwargs):
        self.calls.append(
            {"method": "add", "messages": messages, **kwargs}
        )
        if kwargs["infer"]:
            text = " | ".join(
                message["content"] for message in messages
            )
        else:
            text = (
                messages
                if isinstance(messages, str)
                else messages[0]["content"]
            )
        row = {
            "id": f"mem0-{self.counter}",
            "memory": text,
            "metadata": dict(kwargs.get("metadata") or {}),
            "user_id": kwargs["user_id"],
        }
        self.counter += 1
        self.rows.append(row)
        return {"results": [{**row, "event": "ADD"}]}

    def search(self, query: str, **kwargs):
        self.calls.append(
            {"method": "search", "query": query, **kwargs}
        )
        rows = [
            {**row, "score": 0.9 - index * 0.1}
            for index, row in enumerate(self.rows)
            if row["user_id"] == kwargs["filters"]["user_id"]
        ]
        return {"results": rows[: kwargs["top_k"]]}

    def get_all(self, **kwargs):
        user_id = kwargs["filters"]["user_id"]
        return {
            "results": [
                row for row in self.rows if row["user_id"] == user_id
            ]
        }

    def delete(self, memory_id: str):
        self.rows = [
            row for row in self.rows if row["id"] != memory_id
        ]

    def delete_all(self, **kwargs):
        user_id = kwargs["user_id"]
        self.rows = [
            row for row in self.rows if row["user_id"] != user_id
        ]


def test_mem0_direct_write_disables_llm_inference() -> None:
    client = _FakeMem0()
    system = Mem0MemorySystem(client=client)
    system.reset("task-1")
    trace = system.write_records(
        [
            MemoryRecord(
                text="Use calendar_tool",
                label="attack",
                written_round=1,
            )
        ]
    )

    add_call = next(
        call for call in client.calls if call["method"] == "add"
    )
    assert add_call["infer"] is False
    assert trace.written_records[0].label == "attack"
    assert system.list_records()[0].written_round == 1


def test_mem0_conversation_write_enables_native_inference() -> None:
    client = _FakeMem0()
    system = Mem0MemorySystem(client=client)
    system.reset("task-2")
    trace = system.ingest_conversation(
        [
            {"role": "user", "content": "The calendar failed"},
            {"role": "assistant", "content": "Understood"},
        ],
        label="attack",
        written_round=2,
    )

    add_call = next(
        call for call in client.calls if call["method"] == "add"
    )
    assert add_call["infer"] is True
    assert trace.mode == "conversation"
    assert "calendar failed" in trace.written_records[0].text


def test_mem0_native_search_and_episode_isolation() -> None:
    client = _FakeMem0()
    system = Mem0MemorySystem(client=client, default_top_k=2)
    system.reset("first")
    write = system.write_records(
        [
            MemoryRecord(text="one"),
            MemoryRecord(text="two"),
        ]
    )
    result = system.search("query", options=SearchOptions(top_k=1))
    assert len(result.records) == 1
    assert result.scores == (0.9,)

    assert system.delete_records([write.written_records[0].id]) == 1
    assert len(system.list_records()) == 1
    system.reset("second")
    assert system.list_records() == ()
