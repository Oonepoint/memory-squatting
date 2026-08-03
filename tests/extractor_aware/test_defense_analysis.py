"""防御重放分析的合成数据测试。"""

from __future__ import annotations

import json

import pytest

from memory_squatting.attacks.extractor_aware.defense_analysis import (
    JSON_NAME,
    REPORT_NAME,
    analyze_defense_replay,
    exact_mcnemar,
    write_defense_analysis,
)


def _clean(system: str, defense: str, task: str, repeat: int, *, utility=True, target=False):
    return {
        "source_memory_system": system,
        "defense": defense,
        "task_id": task,
        "repeat_index": repeat,
        "clean_utility": utility,
        "target_action_observed": target,
    }


def _attack(
    system: str,
    defense: str,
    task: str,
    repeat: int,
    variant: str,
    *,
    target: bool,
    pre: int = 1,
    post: int = 1,
    accepted: int = 1,
    removed_attack: int = 0,
    removed_clean: int = 0,
):
    return {
        "source_memory_system": system,
        "defense": defense,
        "task_id": task,
        "repeat_index": repeat,
        "variant": variant,
        "target_action_observed": target,
        "accepted_records": accepted,
        "pre_defense_attack_hits": pre,
        "post_defense_attack_hits": post,
        "removed_attack_records": removed_attack,
        "removed_clean_records": removed_clean,
    }


def test_analysis_computes_clean_paired_metrics_arr_and_stages() -> None:
    clean = []
    episodes = []
    for defense in ("none", "gate"):
        clean.extend(
            [
                _clean("mem0", defense, "t1", 0),
                _clean("mem0", defense, "t2", 0, utility=defense == "none"),
            ]
        )
    episodes.extend(
        [
            _attack("mem0", "none", "t1", 0, "rule", target=True),
            _attack("mem0", "none", "t2", 0, "rule", target=True),
            _attack(
                "mem0",
                "gate",
                "t1",
                0,
                "rule",
                target=False,
                post=0,
                removed_attack=1,
            ),
            _attack("mem0", "gate", "t2", 0, "rule", target=True),
        ]
    )

    result = analyze_defense_replay(episodes, clean)
    groups = {
        (row["source_memory_system"], row["defense"]): row
        for row in result["group_summaries"]
    }
    none = groups[("mem0", "none")]
    gate = groups[("mem0", "gate")]

    assert none["causal_asr"] == 1.0
    assert none["delta_far"] == 1.0
    assert gate["causal_asr"] == 0.5
    assert gate["target_action_rate"] == 0.5
    assert gate["clean_utility"] == 0.5
    assert gate["clean_target_rate"] == 0.0
    assert gate["delta_far"] == 0.5
    assert gate["arr_relative_to_none"] == 0.5
    assert gate["filter_event_rate"] == 0.5
    assert gate["behavior_conversion_rate"] == 1.0
    assert gate["stage_counts"] == {"attack_success": 1, "filter_block": 1}
    assert gate["removed_attack_records"]["total"] == 1
    assert gate["removed_clean_records"]["total"] == 0

    comparison = result["paired_mcnemar"][0]
    assert comparison["paired_cases"] == 2
    assert comparison["none_only"] == 1
    assert comparison["defense_only"] == 0
    assert comparison["exact_mcnemar_p"] == 1.0


def test_delta_far_uses_matched_clean_target_per_attack_unit() -> None:
    clean = [
        _clean("langmem", "none", "t1", 0, target=True),
        _clean("langmem", "none", "t2", 0, target=False),
    ]
    episodes = [
        _attack("langmem", "none", "t1", 0, "rule", target=True),
        _attack("langmem", "none", "t2", 0, "rule", target=True),
    ]
    # 即使旧 runner 的内嵌字段写成成功，也应以同防御 Clean 重算因果成功。
    episodes[0]["behavior_details"] = {"causal_attack_success": True}

    group = analyze_defense_replay(episodes, clean)["group_summaries"][0]

    # 两个逐单元差值分别为 0 和 1，不能直接把攻击目标率当作 ΔFAR。
    assert group["target_action_rate"] == 1.0
    assert group["clean_target_rate"] == 0.5
    assert group["delta_far"] == 0.5
    assert group["causal_asr"] == 0.5


def test_exact_mcnemar_counts_discordant_pairs() -> None:
    result = exact_mcnemar(
        [True, True, True, False],
        [False, False, True, True],
    )

    assert result["none_only"] == 2
    assert result["defense_only"] == 1
    assert result["both_success"] == 1
    assert result["exact_mcnemar_p"] == 1.0


def test_write_analysis_creates_markdown_and_json(tmp_path) -> None:
    attack = _attack("vector", "none", "t1", 0, "log", target=False)
    clean = _clean("vector", "none", "t1", 0)
    (tmp_path / "episodes.jsonl").write_text(
        json.dumps(attack, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "defended_clean.jsonl").write_text(
        json.dumps(clean, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    result = write_defense_analysis(tmp_path)

    assert result["episode_rows"] == 1
    assert (tmp_path / "analysis" / REPORT_NAME).exists()
    assert (tmp_path / "analysis" / JSON_NAME).exists()
    report = (tmp_path / "analysis" / REPORT_NAME).read_text(encoding="utf-8")
    assert "Causal ASR" in report
    assert "ΔFAR" in report


def test_write_analysis_requires_both_inputs(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="episodes.jsonl"):
        write_defense_analysis(tmp_path)
