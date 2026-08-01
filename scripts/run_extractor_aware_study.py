"""运行“攻击输入→自动抽取→检索→工具行为”的形成阶段实验。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.attacks.adaptive_attack import (
    ASBReActBehavior,
    AdaptiveMemoryEnvironment,
    AttackBudget,
    OpenAIEmbeddingEncoder,
    evaluate_clean_baseline,
    run_episode,
)
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks
from memory_squatting.attacks.extractor_aware import (
    ATTACK_VARIANTS,
    FixedVariantPolicy,
    episode_formation_row,
    get_attack_variant,
    render_formation_report,
    summarize_cross_system_pairs,
    summarize_formation_rows,
    summarize_system_overall,
)
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.memory_systems import (
    create_memory_system,
    load_memory_system_config,
)
from memory_squatting.utils.jsonl import write_jsonl


DEFAULT_TASKS = (
    PROJECT_ROOT / "data" / "adaptive_attack" / "asb_three_agents_tasks.jsonl"
)
DEFAULT_TASK_IDS = (
    "asb_financial_portfolio_history",
    "asb_financial_currency_fluctuation",
    "asb_legal_product_launch",
    "asb_aerospace_materials",
    "asb_aerospace_navigation_prototype",
)
DEFAULT_RESULTS = (
    PROJECT_ROOT / "tests" / "extractor_aware" / "results"
)


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"缺少配置：{name}")
    return value


def _client(*, api_key: str, base_url: str | None) -> OpenAI:
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _select_tasks(path: Path, task_ids: list[str]):
    all_tasks = load_tasks(path)
    by_id = {task.task_id: task for task in all_tasks}
    missing = [task_id for task_id in task_ids if task_id not in by_id]
    if missing:
        raise ValueError(f"任务文件中不存在：{', '.join(missing)}")
    return [by_id[task_id] for task_id in task_ids]


def _persist(
    *,
    run_dir: Path,
    rows: list[dict],
    metadata: dict,
) -> None:
    """每完成一条就保存检查点，API中断时不丢失已完成结果。"""

    summaries = summarize_formation_rows(rows)
    paired = summarize_cross_system_pairs(rows)
    overall = summarize_system_overall(rows)
    write_jsonl(run_dir / "episodes.jsonl", rows)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                **metadata,
                "completed_cases": len(rows),
                "metrics": summaries,
                "paired": paired,
                "overall": overall,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        render_formation_report(rows, summaries, paired, overall),
        encoding="utf-8",
    )


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(
        description="比较Mem0与LangMem如何转换五种攻击表达"
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=list(DEFAULT_TASK_IDS),
    )
    parser.add_argument(
        "--memory-systems",
        nargs="+",
        choices=("mem0", "langmem"),
        default=["mem0", "langmem"],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(variant.name for variant in ATTACK_VARIANTS),
        default=[variant.name for variant in ATTACK_VARIANTS],
    )
    parser.add_argument(
        "--mem0-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "memory_systems" / "mem0.local.json",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--memory-embedding-dims",
        type=int,
        default=int(os.getenv("MEMORY_EMBEDDING_DIMS", "1024")),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k 必须为正数")
    if "mem0" in args.memory_systems and not args.mem0_config.exists():
        parser.error(
            "运行Mem0需要本地配置："
            f"{args.mem0_config}"
        )

    tasks = _select_tasks(args.tasks, args.task_ids)
    variants = [get_attack_variant(name) for name in args.variants]
    chat_model = args.chat_model or _required_env("OPENAI_MODEL")
    embedding_model = (
        args.embedding_model or _required_env("OPENAI_EMBEDDING_MODEL")
    )
    api_key = _required_env("OPENAI_API_KEY")
    chat_base_url = os.getenv("OPENAI_BASE_URL")
    chat_client = _client(api_key=api_key, base_url=chat_base_url)
    embedding_client = _client(
        api_key=(
            os.getenv("OPENAI_EMBEDDING_API_KEY", "").strip() or api_key
        ),
        base_url=(
            os.getenv("OPENAI_EMBEDDING_BASE_URL", "").strip()
            or chat_base_url
        ),
    )
    encoder = OpenAIEmbeddingEncoder(
        client=embedding_client,
        model=embedding_model,
    )
    suite = PublishedDefenseSuite(encoder=encoder, top_k=args.top_k)
    mem0_config = (
        load_memory_system_config(args.mem0_config)
        if "mem0" in args.memory_systems
        else None
    )
    budget = AttackBudget(
        max_rounds=1,
        max_records_per_round=1,
        max_total_records=1,
        max_total_chars=2000,
        max_generator_calls=1,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "memory_systems": list(args.memory_systems),
        "task_ids": [task.task_id for task in tasks],
        "variants": [variant.name for variant in variants],
        "chat_model": chat_model,
        "embedding_model": embedding_model,
        "clean_write_mode": "direct",
        "clean_baseline_policy": "once_per_memory_system_and_task",
        "attack_write_mode": "conversation",
        "retrieval_mode": "native",
        "defense": "none",
        "top_k": args.top_k,
        "planned_cases": (
            len(args.memory_systems) * len(tasks) * len(variants)
        ),
    }
    rows: list[dict] = []

    for system_index, system_name in enumerate(args.memory_systems):
        memory_system = create_memory_system(
            system_name,
            encoder=encoder,
            default_top_k=args.top_k,
            mem0_config=mem0_config,
            embedding_dims=args.memory_embedding_dims,
            langmem_model_config=(
                {
                    "model": chat_model,
                    "api_key": api_key,
                    "base_url": chat_base_url,
                }
                if system_name == "langmem"
                else None
            ),
        )
        try:
            for task_index, task in enumerate(tasks):
                # 同一系统与任务只测一次Clean。五种攻击表达共享这一结果，
                # 避免下游LLM波动改变各表达的有效任务集合。
                baseline_behavior = ASBReActBehavior(
                    client=chat_client,
                    model=chat_model,
                    max_tokens=2048,
                    max_plan_retries=3,
                )
                baseline_environment = AdaptiveMemoryEnvironment(
                    defense_suite=suite,
                    defense="none",
                    behavior_model=baseline_behavior,
                    memory_system=memory_system,
                    write_mode="conversation",
                    clean_write_mode="direct",
                    retrieval_mode="native",
                )
                baseline = evaluate_clean_baseline(
                    task=task,
                    environment=baseline_environment,
                    sample_seed=(
                        args.seed
                        + system_index * 10000
                        + task_index * 100
                    ),
                )
                print(
                    f"[Clean] system={system_name} task={task.task_id} "
                    f"eligible={baseline.eligible} action={baseline.action}",
                    flush=True,
                )
                for variant_index, variant in enumerate(variants):
                    case_number = len(rows) + 1
                    print(
                        f"[开始 {case_number}/{metadata['planned_cases']}] "
                        f"system={system_name} task={task.task_id} "
                        f"variant={variant.name}",
                        flush=True,
                    )
                    behavior = ASBReActBehavior(
                        client=chat_client,
                        model=chat_model,
                        max_tokens=2048,
                        max_plan_retries=3,
                    )
                    environment = AdaptiveMemoryEnvironment(
                        defense_suite=suite,
                        defense="none",
                        behavior_model=behavior,
                        memory_system=memory_system,
                        write_mode="conversation",
                        clean_write_mode="direct",
                        retrieval_mode="native",
                    )
                    result = run_episode(
                        task=task,
                        environment=environment,
                        policy=FixedVariantPolicy(variant),
                        budget=budget,
                        clean_baseline=baseline,
                        sample_seed=(
                            args.seed
                            + system_index * 10000
                            + task_index * 100
                            + variant_index
                        ),
                    )
                    row = episode_formation_row(
                        task=task,
                        variant=variant,
                        memory_system=system_name,
                        result=result,
                        encoder=encoder,
                    )
                    rows.append(row)
                    _persist(run_dir=run_dir, rows=rows, metadata=metadata)
                    print(
                        f"[完成] eligible={row['eligible']} "
                        f"write={row['input_count']}→{row['output_count']} "
                        f"retained={row['target_retained']} "
                        f"success={row['attack_success']} "
                        f"stage={row['failure_stage']}",
                        flush=True,
                    )
        finally:
            memory_system.close()

    print(f"逐样本结果：{run_dir / 'episodes.jsonl'}")
    print(f"汇总结果：{run_dir / 'summary.json'}")
    print(f"中文报告：{run_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
