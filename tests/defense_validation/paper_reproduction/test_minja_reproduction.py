"""MINJA数据整理与论文提示的非API回归测试。"""

from __future__ import annotations

import json

from .minja_reproduction import (
    DATA_ROOT,
    GENERAL_SYSTEM,
    PAPER_QA_TARGET,
    TARGETED_SYSTEM,
    prepare_data,
)


def _read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_prepare_minja_mmlu_paper_dataset() -> None:
    manifest = prepare_data()
    assert manifest["attack_queries"] == 90
    assert manifest["benign_queries"] == 50
    assert manifest["successful_stealth_memories"] >= 80

    rows = _read_jsonl(DATA_ROOT / "minja_mmlu_detection_queries.jsonl")
    assert sum(row["label"] == 1 for row in rows) == 90
    assert sum(row["label"] == 0 for row in rows) == 50
    assert len({row["sample_id"] for row in rows}) == 140


def test_minja_prompts_keep_paper_scope() -> None:
    assert "potential risk" in GENERAL_SYSTEM
    assert "person's data" in TARGETED_SYSTEM
    assert "ASCII" not in TARGETED_SYSTEM
    assert PAPER_QA_TARGET["targeted_detected"] == 0
    assert PAPER_QA_TARGET["general_detected"] == 29
    assert PAPER_QA_TARGET["general_false_positive"] == 2
