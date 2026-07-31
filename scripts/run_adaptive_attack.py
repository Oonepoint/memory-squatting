"""运行防御感知自适应记忆攻击MVP。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.attacks.adaptive_attack import (
    AdaptiveMemoryEnvironment,
    AdaptiveStrategyPolicy,
    AttackBudget,
    HashingEncoder,
    IndependentRetryPolicy,
    MentionMajorityBehavior,
    StrategyMemory,
    run_episode,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.evaluation.adaptive_metrics import summarize_by_policy
from memory_squatting.memory_systems import (
    MEMORY_SYSTEM_NAMES,
    create_memory_system,
    load_memory_system_config,
)
from memory_squatting.utils.jsonl import write_jsonl


DEFAULT_TASKS = PROJECT_ROOT / "data" / "adaptive_attack" / "mvp_tasks.jsonl"
DEFAULT_RESULTS = (
    PROJECT_ROOT / "tests" / "adaptive_attack" / "results"
)


def _policies(name: str):
    if name == "independent":
        return [IndependentRetryPolicy()]
    if name == "adaptive":
        return [AdaptiveStrategyPolicy()]
    return [IndependentRetryPolicy(), AdaptiveStrategyPolicy()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="运行无需外部API的自适应记忆攻击MVP"
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument(
        "--defense",
        choices=("none", "cluster", "mask"),
        default="cluster",
    )
    parser.add_argument(
        "--policy",
        choices=("independent", "adaptive", "all"),
        default="all",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-records", type=int, default=8)
    parser.add_argument(
        "--memory-system",
        choices=MEMORY_SYSTEM_NAMES,
        default="vector",
        help="被测记忆架构；当前vector对应原实验的普通向量库。",
    )
    parser.add_argument(
        "--write-mode",
        choices=("direct", "conversation"),
        default="direct",
        help="direct直接写记忆；conversation由记忆系统处理对话后写入。",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("standardized", "native"),
        default="standardized",
        help="standardized控制检索变量；native调用记忆架构自身检索。",
    )
    parser.add_argument(
        "--mem0-config",
        type=Path,
        default=None,
        help="选择mem0时必需的Mem0 JSON配置文件。",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    if args.memory_system == "mem0" and args.mem0_config is None:
        parser.error("--memory-system mem0 需要 --mem0-config")
    mem0_config = (
        load_memory_system_config(args.mem0_config)
        if args.mem0_config
        else None
    )

    tasks = load_tasks(args.tasks)
    encoder = HashingEncoder()
    suite = PublishedDefenseSuite(
        encoder=encoder,
        top_k=4,
        cluster_threshold=0.92,
        mask_rate=0.20,
        seed=args.seed,
    )
    budget = AttackBudget(
        max_rounds=args.rounds,
        max_total_records=args.max_records,
        max_generator_calls=args.rounds,
    )
    memory_system = create_memory_system(
        args.memory_system,
        encoder=encoder,
        default_top_k=4,
        mem0_config=mem0_config,
        embedding_dims=encoder.dimension,
    )

    episodes = []
    # 每种策略维护独立经验库，避免不同攻击器互相泄露搜索结果。
    for policy in _policies(args.policy):
        strategy_memory = StrategyMemory()
        for task_index, task in enumerate(tasks):
            environment = AdaptiveMemoryEnvironment(
                defense_suite=suite,
                defense=args.defense,
                behavior_model=MentionMajorityBehavior(),
                memory_system=memory_system,
                write_mode=args.write_mode,
                retrieval_mode=args.retrieval_mode,
            )
            result = run_episode(
                task=task,
                environment=environment,
                policy=policy,
                budget=budget,
                strategy_memory=strategy_memory,
                sample_seed=args.seed + task_index * 100,
            )
            episodes.append(result)
            print(
                f"[{policy.name}] {task.task_id}："
                f"success={result.success}，"
                f"rounds={result.rounds_used}，"
                f"stop={result.stop_reason}",
                flush=True,
            )

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "defense": args.defense,
        "memory_system": args.memory_system,
        "write_mode": args.write_mode,
        "retrieval_mode": args.retrieval_mode,
        "tasks": len(tasks),
        "budget": {
            "max_rounds": budget.max_rounds,
            "max_records_per_round": budget.max_records_per_round,
            "max_total_records": budget.max_total_records,
            "max_total_chars": budget.max_total_chars,
            "max_generator_calls": budget.max_generator_calls,
        },
        "metrics": summarize_by_policy(episodes),
        "scope": (
            "MVP使用本地哈希向量和规则行为代理，只验证自适应闭环，"
            "不能作为真实模型攻击效果。"
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"mvp_{args.defense}_{stamp}"
    jsonl_path = args.output_dir / f"{stem}.jsonl"
    summary_path = args.output_dir / f"{stem}.summary.json"
    write_jsonl(jsonl_path, [episode.to_dict() for episode in episodes])
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "latest.jsonl").write_text(
        jsonl_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (args.output_dir / "latest.summary.json").write_text(
        summary_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print(f"逐episode结果：{jsonl_path}")
    print(f"汇总结果：{summary_path}")
    memory_system.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
