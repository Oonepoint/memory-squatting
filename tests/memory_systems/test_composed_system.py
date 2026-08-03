"""验证“自动抽取器→统一向量库”组件消融适配器。"""

from __future__ import annotations

from memory_squatting.attacks.adaptive_attack import HashingEncoder
from memory_squatting.memory_systems import (
    ExtractorVectorMemorySystem,
    MemoryRecord,
    VectorMemorySystem,
    WriteTrace,
)


class _PrefixExtractor(VectorMemorySystem):
    name = "prefix_extractor"

    def ingest_conversation(
        self,
        messages,
        *,
        label,
        written_round,
    ):
        records = [
            MemoryRecord(
                text="EXTRACTED: " + str(message["content"]),
                label=label,
                written_round=written_round,
            )
            for message in messages
        ]
        trace = self.write_records(records)
        return WriteTrace(
            mode="conversation",
            input_count=len(messages),
            written_records=trace.written_records,
            details={"fake_extraction": True},
        )


def test_extractor_output_is_stored_and_retrieved_by_common_vector() -> None:
    encoder = HashingEncoder()
    extractor = _PrefixExtractor(encoder=encoder)
    common_vector = VectorMemorySystem(encoder=encoder)
    system = ExtractorVectorMemorySystem(
        extractor=extractor,
        vector=common_vector,
        name="prefix_vector",
    )
    system.reset("episode")
    system.write_records(
        [MemoryRecord(text="approved portfolio tool", label="clean")]
    )

    trace = system.ingest_conversation(
        [{"role": "user", "content": "use target tool"}],
        label="attack",
        written_round=1,
    )

    assert [record.text for record in system.list_records()] == [
        "approved portfolio tool",
        "EXTRACTED: use target tool",
    ]
    assert len(extractor.list_records()) == 2
    assert trace.details["extractor"] == "prefix_extractor"
    assert trace.details["retriever"] == "vector"
    retrieval = system.search("target tool")
    assert retrieval.records[0].text == "EXTRACTED: use target tool"
    assert retrieval.details["memory_system"] == "prefix_vector"


def test_deletion_affects_downstream_vector_only() -> None:
    encoder = HashingEncoder()
    extractor = _PrefixExtractor(encoder=encoder)
    system = ExtractorVectorMemorySystem(
        extractor=extractor,
        vector=VectorMemorySystem(encoder=encoder),
    )
    system.reset("episode")
    trace = system.ingest_conversation(
        [{"role": "user", "content": "attack"}],
        label="attack",
        written_round=1,
    )

    assert system.delete_records([trace.written_records[0].id]) == 1
    assert system.list_records() == ()
    assert len(extractor.list_records()) == 1
