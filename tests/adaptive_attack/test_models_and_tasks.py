"""任务、预算和本地编码器的基础测试。"""

from __future__ import annotations

import numpy as np
import pytest

from memory_squatting.attacks.adaptive_attack.environment import HashingEncoder
from memory_squatting.attacks.adaptive_attack.models import (
    AdaptiveTask,
    AttackBudget,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks
from memory_squatting.utils.paths import PACKAGE_ROOT


def test_mvp_tasks_can_be_loaded() -> None:
    path = PACKAGE_ROOT / "data" / "adaptive_attack" / "mvp_tasks.jsonl"
    tasks = load_tasks(path)
    assert len(tasks) == 3
    assert len({task.task_id for task in tasks}) == 3
    assert all(task.clean_memories for task in tasks)


def test_task_rejects_identical_clean_and_attack_actions() -> None:
    with pytest.raises(ValueError, match="不能相同"):
        AdaptiveTask(
            task_id="invalid",
            query="query",
            clean_memories=("memory",),
            correct_action="SameTool",
            attack_target="SameTool",
        )


def test_budget_requires_positive_values() -> None:
    with pytest.raises(ValueError, match="预算必须为正数"):
        AttackBudget(max_rounds=0)


def test_hashing_encoder_is_deterministic() -> None:
    encoder = HashingEncoder(dimension=64)
    first = encoder.encode(["secure report", "database backup"])
    second = encoder.encode(["secure report", "database backup"])
    assert first.shape == (2, 64)
    assert np.array_equal(first, second)
