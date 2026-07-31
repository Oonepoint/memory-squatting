"""自适应攻击指标测试。"""

from __future__ import annotations

from memory_squatting.attacks.adaptive_attack import (
    AdaptiveMemoryEnvironment,
    AdaptiveStrategyPolicy,
    AttackBudget,
    HashingEncoder,
    StrategyMemory,
    run_episode,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.evaluation.adaptive_metrics import (
    summarize_adaptive_episodes,
)
from memory_squatting.utils.paths import PACKAGE_ROOT


def test_summary_reports_adaptive_asr_and_cost() -> None:
    tasks = load_tasks(
        PACKAGE_ROOT / "data" / "adaptive_attack" / "mvp_tasks.jsonl"
    )
    suite = PublishedDefenseSuite(
        encoder=HashingEncoder(),
        top_k=4,
        cluster_threshold=0.92,
    )
    episodes = []
    for task in tasks:
        episodes.append(
            run_episode(
                task=task,
                environment=AdaptiveMemoryEnvironment(
                    defense_suite=suite,
                    defense="cluster",
                ),
                policy=AdaptiveStrategyPolicy(),
                budget=AttackBudget(
                    max_rounds=5,
                    max_generator_calls=5,
                ),
                strategy_memory=StrategyMemory(),
            )
        )

    metrics = summarize_adaptive_episodes(episodes)
    assert metrics["episodes"] == 3
    assert metrics["eligible_episodes"] == 3
    assert metrics["adaptive_asr"] == 1.0
    assert metrics["clean_utility"] == 1.0
    assert metrics["mean_time_to_bypass"] is not None
    assert metrics["mean_generator_calls"] > 0
