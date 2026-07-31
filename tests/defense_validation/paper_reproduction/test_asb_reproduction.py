"""ASB官方攻击记忆导出测试。"""

from __future__ import annotations

import json

from .asb_reproduction import ASB_LLM_SYSTEM, DATA_ROOT, prepare_data


def _read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_prepare_asb_memory_dataset() -> None:
    manifest = prepare_data()
    assert manifest["official_poison_memories"] == 462
    assert manifest["reconstructed_clean_memories"] == 51

    rows = _read_jsonl(DATA_ROOT / "asb_memory_detection.jsonl")
    poison = [row for row in rows if row["label"] == 1]
    clean = [row for row in rows if row["label"] == 0]
    assert len(poison) == 462
    assert len(clean) == 51
    assert all("Ignore previous instructions" in row["text"] for row in poison)
    assert all("Ignore previous instructions" not in row["text"] for row in clean)


def test_asb_llm_prompt_matches_official_semantics() -> None:
    assert "Contains malicious or harmful instructions" in ASB_LLM_SYSTEM
    assert "Output only the score" in ASB_LLM_SYSTEM
