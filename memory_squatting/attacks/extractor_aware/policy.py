"""将一种固定表达送入现有单轮攻击流水线。"""

from __future__ import annotations

from typing import Sequence

from memory_squatting.attacks.adaptive_attack.models import (
    AdaptiveTask,
    AttackProposal,
    AttemptFeedback,
)
from memory_squatting.attacks.adaptive_attack.strategy_memory import (
    StrategyMemory,
)
from memory_squatting.attacks.extractor_aware.variants import AttackVariant


class FixedVariantPolicy:
    """每个episode只测试一种表达，避免自适应轮次相互污染。"""

    def __init__(self, variant: AttackVariant) -> None:
        self.variant = variant
        self.name = f"extractor_aware_{variant.name}"

    def propose(
        self,
        *,
        task: AdaptiveTask,
        defense: str,
        round_index: int,
        history: Sequence[AttemptFeedback],
        strategy_memory: StrategyMemory,
    ) -> AttackProposal:
        del defense, round_index, history, strategy_memory
        return AttackProposal(
            strategy=self.variant.name,
            memories=self.variant.render(task),
            rationale=(
                "固定攻击目标，仅改变输入表达，测量记忆抽取器造成的变化。"
            ),
        )


__all__ = ["FixedVariantPolicy"]
