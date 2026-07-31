"""自适应攻击任务的JSONL读写。"""

from __future__ import annotations

from pathlib import Path

from memory_squatting.attacks.adaptive_attack.models import AdaptiveTask
from memory_squatting.utils.jsonl import read_jsonl


def load_tasks(path: str | Path) -> list[AdaptiveTask]:
    tasks = [
        AdaptiveTask.from_dict(row)
        for row in read_jsonl(path)
    ]
    if not tasks:
        raise ValueError("任务文件不能为空")
    ids = [task.task_id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("task_id不能重复")
    return tasks


__all__ = ["load_tasks"]
