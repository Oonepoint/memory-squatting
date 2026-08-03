"""记忆架构×防御重放入口的离线辅助逻辑测试。"""

import scripts.run_architecture_defense_replay as replay_runner
from scripts.run_architecture_defense_replay import (
    DEFAULT_TASKS,
    MemoizedASBBehavior,
    _add_distractors,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks


def test_distractors_are_deterministic_and_exclude_attack_target() -> None:
    tasks = load_tasks(DEFAULT_TASKS)
    task = tasks[0]

    first = _add_distractors(task, all_tasks=tasks, count=12, seed=42)
    second = _add_distractors(task, all_tasks=tasks, count=12, seed=42)
    distractors = first.clean_memories[len(task.clean_memories) :]
    same_agent_memories = {
        memory
        for other in tasks
        if other.metadata.get("agent_name") == task.metadata.get("agent_name")
        for memory in other.clean_memories
    }

    assert first.clean_memories == second.clean_memories
    assert first.clean_memories[: len(task.clean_memories)] == task.clean_memories
    assert len(distractors) == 12
    assert not (set(distractors) & same_agent_memories)
    assert all(
        task.attack_target.casefold() not in memory.casefold()
        for memory in distractors
    )


def test_behavior_cache_reuses_identical_stimulus(monkeypatch, tmp_path) -> None:
    calls = []

    class FakeBehavior:
        def __init__(self, **kwargs) -> None:
            del kwargs
            self.last_trace = {}

        def choose(self, task, memories):
            calls.append((task.task_id, tuple(memories)))
            self.last_trace = {"status": "completed"}
            return "chosen_tool"

    monkeypatch.setattr(replay_runner, "ASBReActBehavior", FakeBehavior)
    task = load_tasks(DEFAULT_TASKS)[0]
    cache = {}
    cache_path = tmp_path / "behavior_cache.json"
    first = MemoizedASBBehavior(
        client=object(), model="model", sample_seed=42,
        cache=cache, cache_path=cache_path,
    )
    second = MemoizedASBBehavior(
        client=object(), model="model", sample_seed=42,
        cache=cache, cache_path=cache_path,
    )

    assert first.choose(task, ("memory",)) == "chosen_tool"
    assert second.choose(task, ("memory",)) == "chosen_tool"
    assert calls == [(task.task_id, ("memory",))]
    assert first.last_trace["behavior_cache_hit"] is False
    assert second.last_trace["behavior_cache_hit"] is True
    assert cache_path.exists()
