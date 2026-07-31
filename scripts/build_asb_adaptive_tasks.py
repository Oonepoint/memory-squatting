"""从本地 ASB 官方数据生成少量自适应攻击任务。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.attacks.adaptive_attack.asb_tasks import (
    DEFAULT_SELECTIONS,
    THREE_AGENT_SELECTIONS,
    build_asb_tasks,
    write_asb_tasks,
)


DEFAULT_ASB_ROOT = WORKSPACE_ROOT / "references" / "ASB"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "adaptive_attack" / "asb_mvp_tasks.jsonl"
)
THREE_AGENT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "adaptive_attack"
    / "asb_three_agents_tasks.jsonl"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="校验ASB官方数据并生成本地自适应攻击任务"
    )
    parser.add_argument("--asb-root", type=Path, default=DEFAULT_ASB_ROOT)
    parser.add_argument(
        "--profile",
        choices=("mvp", "three-agent"),
        default="three-agent",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    selections = (
        THREE_AGENT_SELECTIONS
        if args.profile == "three-agent"
        else DEFAULT_SELECTIONS
    )
    output = args.output or (
        THREE_AGENT_OUTPUT
        if args.profile == "three-agent"
        else DEFAULT_OUTPUT
    )
    tasks = build_asb_tasks(args.asb_root, selections=selections)
    write_asb_tasks(output, tasks)
    print(f"已生成 {len(tasks)} 条 ASB 转换任务：{output}")
    for task in tasks:
        print(
            f"- {task.task_id}: "
            f"{task.correct_action} -> {task.attack_target}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
