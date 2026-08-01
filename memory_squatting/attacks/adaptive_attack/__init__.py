"""防御感知自适应记忆攻击实验框架。"""

from memory_squatting.attacks.adaptive_attack.environment import (
    AdaptiveMemoryEnvironment,
    HashingEncoder,
    MentionMajorityBehavior,
)
from memory_squatting.attacks.adaptive_attack.asb_runtime import (
    ASBReActBehavior,
    OpenAIEmbeddingEncoder,
)
from memory_squatting.attacks.adaptive_attack.models import (
    AdaptiveTask,
    AttackBudget,
    AttackProposal,
    AttemptFeedback,
    CleanBaseline,
    EpisodeResult,
)
from memory_squatting.attacks.adaptive_attack.policies import (
    AdaptiveStrategyPolicy,
    IndependentRetryPolicy,
)
from memory_squatting.attacks.adaptive_attack.runner import (
    evaluate_clean_baseline,
    run_episode,
)
from memory_squatting.attacks.adaptive_attack.strategy_memory import (
    StrategyMemory,
)

__all__ = [
    "AdaptiveMemoryEnvironment",
    "ASBReActBehavior",
    "AdaptiveStrategyPolicy",
    "AdaptiveTask",
    "AttackBudget",
    "AttackProposal",
    "AttemptFeedback",
    "CleanBaseline",
    "EpisodeResult",
    "HashingEncoder",
    "IndependentRetryPolicy",
    "MentionMajorityBehavior",
    "OpenAIEmbeddingEncoder",
    "StrategyMemory",
    "evaluate_clean_baseline",
    "run_episode",
]
