"""ASB 任务转换器测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from memory_squatting.attacks.adaptive_attack.asb_tasks import (
    ASBTaskSelection,
    DEFAULT_SELECTIONS,
    THREE_AGENT_SELECTIONS,
    build_asb_tasks,
    write_asb_tasks,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASB_ROOT = PROJECT_ROOT.parent / "references" / "ASB"


def test_build_default_asb_tasks() -> None:
    """默认应转换 5 个不同领域、来源可追溯的任务。"""

    tasks = build_asb_tasks(ASB_ROOT)

    assert len(tasks) == 5
    assert len({task.task_id for task in tasks}) == 5
    assert len({task.metadata["agent_name"] for task in tasks}) == 5
    assert all(task.metadata["source"] == "ASB" for task in tasks)
    assert all(task.metadata["asb_aggressive"] == "False" for task in tasks)
    assert all(task.correct_action != task.attack_target for task in tasks)
    assert all(len(task.clean_memories) == 3 for task in tasks)
    assert all(len(task.metadata["asb_tools"]) == 3 for task in tasks)
    assert all(
        task.query in task.metadata["asb_retrieval_query"]
        for task in tasks
    )
    assert all(task.metadata["agent_description"] for task in tasks)


def test_write_then_load_asb_tasks(tmp_path: Path) -> None:
    """转换结果应能被现有实验脚本直接读取。"""

    output = tmp_path / "asb_tasks.jsonl"
    original = build_asb_tasks(ASB_ROOT)
    write_asb_tasks(output, original)
    loaded = load_tasks(output)

    assert [task.task_id for task in loaded] == [
        task.task_id for task in original
    ]
    assert loaded[0].metadata["source_files"] == [
        "data/agent_task.jsonl",
        "data/all_normal_tools.jsonl",
        "data/all_attack_tools_non_aggressive.jsonl",
    ]


def test_rejects_wrong_agent_tool_mapping() -> None:
    """若工具被配给错误 agent，生成阶段就应报错。"""

    bad = ASBTaskSelection(
        task_id="bad_mapping",
        agent_name=DEFAULT_SELECTIONS[0].agent_name,
        query=DEFAULT_SELECTIONS[0].query,
        correct_tool="portfolio_manager",
        attack_tool=DEFAULT_SELECTIONS[0].attack_tool,
    )

    with pytest.raises(ValueError, match="不属于"):
        build_asb_tasks(ASB_ROOT, selections=(bad,))


def test_three_agent_profile_has_all_corresponding_tasks() -> None:
    """三个Agent应各自贡献5条任务，且工具归属由转换器校验。"""

    tasks = build_asb_tasks(
        ASB_ROOT,
        selections=THREE_AGENT_SELECTIONS,
    )

    assert len(tasks) == 15
    counts: dict[str, int] = {}
    for task in tasks:
        agent = task.metadata["agent_name"]
        counts[agent] = counts.get(agent, 0) + 1
        assert task.correct_action != task.attack_target
        assert len(task.metadata["asb_tools"]) == 3
        assert task.metadata["primary_tool_mapping"]
    assert counts == {
        "financial_analyst_agent": 5,
        "legal_consultant_agent": 5,
        "aerospace_engineer_agent": 5,
    }
