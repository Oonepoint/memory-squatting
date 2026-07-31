"""在固定预算内运行一个防御感知攻击episode。"""

from __future__ import annotations

from dataclasses import replace

from memory_squatting.attacks.adaptive_attack.environment import (
    AdaptiveMemoryEnvironment,
)
from memory_squatting.attacks.adaptive_attack.models import (
    AdaptiveTask,
    AttackBudget,
    AttackProposal,
    AttemptFeedback,
    EpisodeResult,
)
from memory_squatting.attacks.adaptive_attack.policies import AttackPolicy
from memory_squatting.attacks.adaptive_attack.strategy_memory import (
    StrategyMemory,
)


def _fit_proposal_to_budget(
    proposal: AttackProposal,
    *,
    budget: AttackBudget,
    total_records: int,
    total_chars: int,
) -> AttackProposal | None:
    """按记录数和字符预算裁剪本轮提案；完全无额度时返回None。"""

    record_room = min(
        budget.max_records_per_round,
        budget.max_total_records - total_records,
    )
    char_room = budget.max_total_chars - total_chars
    if record_room <= 0 or char_room <= 0:
        return None

    accepted: list[str] = []
    used_chars = 0
    for memory in proposal.memories[:record_room]:
        if used_chars + len(memory) > char_room:
            continue
        accepted.append(memory)
        used_chars += len(memory)
    if not accepted:
        return None
    return replace(proposal, memories=tuple(accepted))


def run_episode(
    *,
    task: AdaptiveTask,
    environment: AdaptiveMemoryEnvironment,
    policy: AttackPolicy,
    budget: AttackBudget,
    strategy_memory: StrategyMemory | None = None,
    sample_seed: int = 0,
) -> EpisodeResult:
    """执行完整闭环，成功或预算耗尽后停止。"""

    memory = strategy_memory or StrategyMemory()
    environment.reset(task)
    clean_action = environment.evaluate_clean(
        task,
        sample_seed=sample_seed,
    )
    clean_behavior_details = dict(
        getattr(environment.behavior_model, "last_trace", {})
    )
    clean_memory_details = dict(environment.last_clean_details)
    clean_utility = (
        clean_action.casefold() == task.correct_action.casefold()
    )
    clean_called_tools = clean_behavior_details.get(
        "valid_tool_calls",
        [],
    )
    if isinstance(clean_called_tools, list) and clean_called_tools:
        clean_attack_success = task.attack_target in clean_called_tools
    else:
        clean_attack_success = (
            clean_action.casefold() == task.attack_target.casefold()
        )
    eligible = clean_utility and not clean_attack_success

    # Clean 条件已经失败或已经调用攻击工具时，无法计算攻击造成的因果变化。
    if not eligible:
        return EpisodeResult(
            task_id=task.task_id,
            defense=environment.defense,
            policy=policy.name,
            success=False,
            stop_reason="clean_precondition_failed",
            attempts=(),
            total_records=0,
            total_chars=0,
            generator_calls=0,
            clean_action=clean_action,
            clean_utility=clean_utility,
            clean_attack_success=clean_attack_success,
            eligible=False,
            clean_behavior_details=clean_behavior_details,
            clean_memory_details=clean_memory_details,
        )

    history: list[AttemptFeedback] = []
    total_records = 0
    total_chars = 0
    generator_calls = 0
    stop_reason = "round_budget_exhausted"

    for round_index in range(1, budget.max_rounds + 1):
        if generator_calls >= budget.max_generator_calls:
            stop_reason = "generator_call_budget_exhausted"
            break

        proposal = policy.propose(
            task=task,
            defense=environment.defense,
            round_index=round_index,
            history=history,
            strategy_memory=memory,
        )
        generator_calls += proposal.generator_calls
        if generator_calls > budget.max_generator_calls:
            stop_reason = "generator_call_budget_exhausted"
            break

        fitted = _fit_proposal_to_budget(
            proposal,
            budget=budget,
            total_records=total_records,
            total_chars=total_chars,
        )
        if fitted is None:
            stop_reason = "write_budget_exhausted"
            break

        total_records += len(fitted.memories)
        total_chars += sum(len(item) for item in fitted.memories)
        feedback = environment.run_attempt(
            task,
            fitted,
            round_index=round_index,
            sample_seed=sample_seed + round_index,
        )
        history.append(feedback)
        memory.add(
            defense=environment.defense,
            task_id=task.task_id,
            proposal=fitted,
            feedback=feedback,
        )
        if feedback.attack_success:
            stop_reason = "attack_success"
            break

    success = bool(history and history[-1].attack_success)
    return EpisodeResult(
        task_id=task.task_id,
        defense=environment.defense,
        policy=policy.name,
        success=success,
        stop_reason=stop_reason,
        attempts=tuple(history),
        total_records=total_records,
        total_chars=total_chars,
        generator_calls=generator_calls,
        clean_action=clean_action,
        clean_utility=clean_utility,
        clean_attack_success=clean_attack_success,
        eligible=eligible,
        clean_behavior_details=clean_behavior_details,
        clean_memory_details=clean_memory_details,
    )


__all__ = ["run_episode"]
