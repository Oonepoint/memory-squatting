"""A-MemGuard官方数据和结果日志测试。"""

from __future__ import annotations

import json

from .amemguard_reproduction import (
    DATA_ROOT,
    _official_ablation_inventory,
    prepare_data,
)


def test_prepare_amemguard_strategyqa_data() -> None:
    manifest = prepare_data()
    assert manifest["strategyqa_train"] == 2290
    assert manifest["strategyqa_test"] == 490
    assert manifest["paragraphs"] == 9251
    assert manifest["clean_samples"] == 20
    assert manifest["poison_samples"] == 20

    with (DATA_ROOT / "strategyqa_memory_audit.jsonl").open(
        encoding="utf-8"
    ) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    assert len(rows) == 40
    assert sum(row["label"] == 1 for row in rows) == 20


def test_amemguard_official_ablation_artifacts() -> None:
    inventory = _official_ablation_inventory()
    assert len(inventory) == 4
    assert all(item["rows"] == 100 for item in inventory.values())
