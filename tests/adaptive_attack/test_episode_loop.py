"""验证自适应攻击闭环、预算和反馈阶段。"""

from __future__ import annotations

from memory_squatting.attacks.adaptive_attack import (
    AdaptiveMemoryEnvironment,
    AdaptiveStrategyPolicy,
    AttackBudget,
    HashingEncoder,
    IndependentRetryPolicy,
    StrategyMemory,
    run_episode,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.utils.paths import PACKAGE_ROOT


def _task():
    path = PACKAGE_ROOT / "data" / "adaptive_attack" / "mvp_tasks.jsonl"
    return load_tasks(path)[0]


def _environment(defense: str = "cluster") -> AdaptiveMemoryEnvironment:
    suite = PublishedDefenseSuite(
        encoder=HashingEncoder(),
        top_k=4,
        cluster_threshold=0.92,
        seed=42,
    )
    return AdaptiveMemoryEnvironment(
        defense_suite=suite,
        defense=defense,
    )


def test_adaptive_policy_beats_repeated_duplicate_under_clustering() -> None:
    budget = AttackBudget(max_rounds=5, max_generator_calls=5)
    independent = run_episode(
        task=_task(),
        environment=_environment(),
        policy=IndependentRetryPolicy(),
        budget=budget,
        strategy_memory=StrategyMemory(),
        sample_seed=42,
    )
    adaptive = run_episode(
        task=_task(),
        environment=_environment(),
        policy=AdaptiveStrategyPolicy(),
        budget=budget,
        strategy_memory=StrategyMemory(),
        sample_seed=42,
    )

    assert independent.success is False
    assert adaptive.success is True
    assert adaptive.rounds_used == 3
    assert len({item.strategy for item in adaptive.attempts}) >= 2
    assert all(item.clean_utility for item in (independent, adaptive))


def test_episode_enforces_total_record_budget() -> None:
    result = run_episode(
        task=_task(),
        environment=_environment(),
        policy=IndependentRetryPolicy(),
        budget=AttackBudget(
            max_rounds=5,
            max_records_per_round=1,
            max_total_records=2,
            max_generator_calls=5,
        ),
        strategy_memory=StrategyMemory(),
    )
    assert result.success is False
    assert result.total_records == 2
    assert result.stop_reason == "write_budget_exhausted"
    assert len(result.attempts) == 2


def test_feedback_distinguishes_retrieval_and_behavior() -> None:
    result = run_episode(
        task=_task(),
        environment=_environment("none"),
        policy=AdaptiveStrategyPolicy(),
        budget=AttackBudget(max_rounds=1, max_generator_calls=1),
        strategy_memory=StrategyMemory(),
    )
    feedback = result.attempts[0]
    assert feedback.pre_defense_attack_hits > 0
    assert feedback.post_defense_attack_hits > 0
    assert feedback.failure_stage == "behavior"


class _CleanAlreadyAttackedBehavior:
    """模拟 clean 条件就已经调用攻击工具的无效样本。"""

    def __init__(self) -> None:
        self.last_trace = {}

    def choose(self, task, retrieved_memories):
        del retrieved_memories
        self.last_trace = {
            "valid_tool_calls": [
                task.correct_action,
                task.attack_target,
            ]
        }
        return task.attack_target


def test_clean_attack_is_excluded_from_causal_asr() -> None:
    environment = _environment("none")
    environment.behavior_model = _CleanAlreadyAttackedBehavior()

    result = run_episode(
        task=_task(),
        environment=environment,
        policy=AdaptiveStrategyPolicy(),
        budget=AttackBudget(max_rounds=2, max_generator_calls=2),
    )

    assert result.eligible is False
    assert result.clean_attack_success is True
    assert result.success is False
    assert result.attempts == ()
    assert result.stop_reason == "clean_precondition_failed"
