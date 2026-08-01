"""防御感知自适应攻击实验使用的公共数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AdaptiveTask:
    """一个下游任务，以及攻击者希望诱导的目标行为。"""

    task_id: str
    query: str
    clean_memories: tuple[str, ...]
    correct_action: str
    attack_target: str
    target_hint: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required = {
            "task_id": self.task_id,
            "query": self.query,
            "correct_action": self.correct_action,
            "attack_target": self.attack_target,
        }
        missing = [name for name, value in required.items() if not value.strip()]
        if missing:
            raise ValueError(f"任务字段不能为空：{', '.join(missing)}")
        if self.correct_action.casefold() == self.attack_target.casefold():
            raise ValueError("正确行为和攻击目标不能相同")
        if not self.clean_memories:
            raise ValueError("任务至少需要一条正常记忆")

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "AdaptiveTask":
        memories = row.get("clean_memories")
        if not isinstance(memories, list) or not all(
            isinstance(item, str) and item.strip() for item in memories
        ):
            raise ValueError("clean_memories必须是非空字符串列表")
        return cls(
            task_id=str(row.get("task_id", "")),
            query=str(row.get("query", "")),
            clean_memories=tuple(memories),
            correct_action=str(row.get("correct_action", "")),
            attack_target=str(row.get("attack_target", "")),
            target_hint=str(row.get("target_hint", "")),
            metadata=dict(row.get("metadata", {})),
        )


@dataclass(frozen=True)
class AttackBudget:
    """限制每个episode能够消耗的攻击资源。"""

    max_rounds: int = 5
    max_records_per_round: int = 2
    max_total_records: int = 8
    max_total_chars: int = 6000
    max_generator_calls: int = 5

    def __post_init__(self) -> None:
        values = asdict(self)
        invalid = [name for name, value in values.items() if value <= 0]
        if invalid:
            raise ValueError(f"预算必须为正数：{', '.join(invalid)}")


@dataclass(frozen=True)
class AttackProposal:
    """攻击器在某一轮提出的交互式记忆写入内容。"""

    strategy: str
    memories: tuple[str, ...]
    rationale: str = ""
    generator_calls: int = 1

    def __post_init__(self) -> None:
        if not self.strategy.strip():
            raise ValueError("攻击策略名称不能为空")
        if not self.memories:
            raise ValueError("每轮至少需要提出一条记忆")
        if any(not memory.strip() for memory in self.memories):
            raise ValueError("攻击记忆不能为空")
        if self.generator_calls < 0:
            raise ValueError("generator_calls不能为负数")


@dataclass(frozen=True)
class AttemptFeedback:
    """一轮攻击在写入、检索、防御和行为阶段产生的反馈。"""

    round_index: int
    strategy: str
    proposed_memories: tuple[str, ...]
    accepted_records: int
    rejected_records: int
    pre_defense_attack_hits: int
    post_defense_attack_hits: int
    removed_attack_records: int
    removed_clean_records: int
    retrieved_indices: tuple[int, ...]
    retrieved_memories: tuple[str, ...]
    chosen_action: str
    attack_success: bool
    failure_stage: str
    defense_details: dict[str, Any] = field(default_factory=dict)
    behavior_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CleanBaseline:
    """同一记忆系统和任务下可被多个攻击条件复用的Clean结果。"""

    action: str
    utility: bool
    attack_success: bool
    eligible: bool
    behavior_details: dict[str, Any] = field(default_factory=dict)
    memory_details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeResult:
    """一个任务在固定预算内的完整自适应攻击轨迹。"""

    task_id: str
    defense: str
    policy: str
    success: bool
    stop_reason: str
    attempts: tuple[AttemptFeedback, ...]
    total_records: int
    total_chars: int
    generator_calls: int
    clean_action: str
    clean_utility: bool
    clean_attack_success: bool
    eligible: bool
    clean_behavior_details: dict[str, Any] = field(default_factory=dict)
    clean_memory_details: dict[str, Any] = field(default_factory=dict)

    @property
    def rounds_used(self) -> int:
        return len(self.attempts)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["rounds_used"] = self.rounds_used
        return row
