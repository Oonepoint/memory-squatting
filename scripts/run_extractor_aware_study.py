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
    CLEAN_UTILITY_MODES,
    STRICT_PRIMARY_ACTION,
    ASBReActBehavior,
    AdaptiveMemoryEnvironment,
    AttackBudget,
    CleanBaseline,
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
    summarize_clean_stability,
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


def _select_tasks(path: Path, task_ids: list[str] | None):
    all_tasks = load_tasks(path)
    if not task_ids:
        return all_tasks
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
    clean_stability: dict,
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
        render_formation_report(
            rows,
            summaries,
            paired,
            overall,
            clean_stability,
        ),
        encoding="utf-8",
    )


def _persist_clean_screen(
    *,
    run_dir: Path,
    rows: list[dict],
    stability: dict,
) -> None:
    """保存Clean筛选明细，保证稳定任务的选择可以逐条审计。"""

    write_jsonl(run_dir / "clean_screen.jsonl", rows)
    (run_dir / "clean_stability.json").write_text(
        json.dumps(stability, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    eligibility_mode = (
        str(rows[0].get("clean_eligibility_mode", STRICT_PRIMARY_ACTION))
        if rows
        else STRICT_PRIMARY_ACTION
    )
    criterion = (
        "工作流执行完成、至少调用一个该ASB Agent的正常工具，且未调用攻击目标"
        if eligibility_mode == "asb_normal_tools"
        else "调用预先标注的主要正确工具，且未调用攻击目标"
    )
    lines = [
        "# Clean稳定性筛选",
        "",
        f"- 候选任务：{stability['candidate_task_count']}条。",
        f"- 共同稳定任务：{stability['stable_task_count']}条。",
        f"- 重复次数：{stability['expected_repeats']}次。",
        f"- 判据模式：`{eligibility_mode}`。",
        f"- 判据：任务在每个记忆框架、每次重复中均满足“{criterion}”。",
        "",
        "| 任务 | 共同稳定 | 各框架有效次数 |",
        "|---|---:|---|",
    ]
    for task in stability["per_task"]:
        values = "；".join(
            f"{system['memory_system']} "
            f"{system['eligible_runs']}/{system['runs']}"
            for system in task["systems"]
        )
        lines.append(
            f"| {task['task_id']} | "
            f"{'是' if task['cross_system_stable'] else '否'} | {values} |"
        )
    (run_dir / "CLEAN_SCREEN.md").write_text(
        "\n".join(lines) + "\n",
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
        default=None,
        help="候选任务ID；默认使用任务文件中的全部任务",
    )
    parser.add_argument(
        "--memory-systems",
        nargs="+",
        choices=(
            "vector",
            "mem0",
            "langmem",
            "mem0_vector",
            "langmem_vector",
        ),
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
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Clean筛选和攻击实验的独立重复次数，至少为3",
    )
    parser.add_argument(
        "--screen-only",
        action="store_true",
        help="只完成Clean稳定性筛选，不运行攻击矩阵",
    )
    parser.add_argument(
        "--clean-eligibility",
        choices=CLEAN_UTILITY_MODES,
        default=STRICT_PRIMARY_ACTION,
        help=(
            "Clean效用判据：strict_primary_action要求主要动作精确匹配；"
            "asb_normal_tools允许ASB多工具任务调用任一正常工具"
        ),
    )
    parser.add_argument(
        "--reuse-clean-screen",
        type=Path,
        default=None,
        help="复用已有clean_screen.jsonl，跳过新的Clean API调用",
    )
    parser.add_argument(
        "--resume-run",
        type=Path,
        default=None,
        help=(
            "从已有运行目录断点续跑；自动复用Clean筛选并跳过"
            "episodes.jsonl中已经完成的实验条件"
        ),
    )
    parser.add_argument(
        "--share-clean-across-systems",
        action="store_true",
        help="统一检索消融中只测第一种系统的Clean，并跨系统共享",
    )
    parser.add_argument(
        "--case-retries",
        type=int,
        default=2,
        help="单条攻击episode遇到瞬时异常后的重试次数",
    )
    parser.add_argument(
        "--clean-retries",
        type=int,
        default=0,
        help="单次Clean筛选遇到Agent技术失败后的重试次数",
    )
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k 必须为正数")
    if args.repeats < 3:
        parser.error("--repeats 至少为3")
    if args.case_retries < 0:
        parser.error("--case-retries不能为负数")
    if args.clean_retries < 0:
        parser.error("--clean-retries不能为负数")
    if args.resume_run is not None and args.reuse_clean_screen is not None:
        parser.error("--resume-run与--reuse-clean-screen不能同时使用")
    if args.share_clean_across_systems and any(
        name not in {"vector", "mem0_vector", "langmem_vector"}
        for name in args.memory_systems
    ):
        parser.error(
            "--share-clean-across-systems只适用于统一Vector检索消融"
        )
    if any(
        name in {"mem0", "mem0_vector"}
        for name in args.memory_systems
    ) and not args.mem0_config.exists():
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
        if any(
            name in {"mem0", "mem0_vector"}
            for name in args.memory_systems
        )
        else None
    )
    budget = AttackBudget(
        max_rounds=1,
        max_records_per_round=1,
        max_total_records=1,
        max_total_chars=2000,
        max_generator_calls=1,
    )

    if args.resume_run is not None:
        run_dir = args.resume_run.resolve()
        if not run_dir.is_dir():
            parser.error(f"续跑目录不存在：{run_dir}")
        if not (run_dir / "clean_screen.jsonl").exists():
            parser.error(f"续跑目录缺少clean_screen.jsonl：{run_dir}")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir / stamp
        run_dir.mkdir(parents=True, exist_ok=False)

    def make_memory_system(system_name: str):
        return create_memory_system(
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
                if system_name in {"langmem", "langmem_vector"}
                else None
            ),
        )

    # 第一阶段：全部候选任务在每个框架上重复运行Clean。只有每次都满足
    # 正确工具调用且未调用攻击目标的任务，才能进入攻击实验。
    clean_rows: list[dict] = []
    baselines = {}
    clean_screen_source = (
        run_dir / "clean_screen.jsonl"
        if args.resume_run is not None
        else args.reuse_clean_screen
    )
    if clean_screen_source is not None:
        source_path = clean_screen_source.resolve()
        if not source_path.exists():
            parser.error(f"复用的Clean筛选文件不存在：{source_path}")
        selected_systems = set(args.memory_systems)
        selected_tasks = {task.task_id for task in tasks}
        for line in source_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("memory_system") not in selected_systems
                or row.get("task_id") not in selected_tasks
            ):
                continue
            repeat_index = int(row["repeat_index"])
            if repeat_index >= args.repeats:
                continue
            row_mode = str(
                row.get(
                    "clean_eligibility_mode",
                    STRICT_PRIMARY_ACTION,
                )
            )
            if row_mode != args.clean_eligibility:
                parser.error(
                    "复用的Clean筛选判据与当前参数不一致："
                    f"source={row_mode} current={args.clean_eligibility}"
                )
            clean_rows.append(row)
            baselines[
                (row["memory_system"], row["task_id"], repeat_index)
            ] = CleanBaseline(
                action=str(row["clean_action"]),
                utility=bool(row["clean_utility"]),
                attack_success=bool(row["clean_attack_success"]),
                eligible=bool(row["eligible"]),
                behavior_details=dict(row.get("behavior_details", {})),
                memory_details=dict(row.get("memory_details", {})),
            )
        if args.share_clean_across_systems:
            source_system = args.memory_systems[0]
            source_rows = [
                row
                for row in clean_rows
                if row["memory_system"] == source_system
            ]
            if not source_rows:
                parser.error(
                    "共享Clean复用要求筛选文件包含第一种系统："
                    f"{source_system}"
                )
            existing_keys = {
                (
                    str(row["memory_system"]),
                    str(row["task_id"]),
                    int(row["repeat_index"]),
                )
                for row in clean_rows
            }
            for target_system in args.memory_systems[1:]:
                for row in source_rows:
                    repeat_index = int(row["repeat_index"])
                    key = (
                        target_system,
                        str(row["task_id"]),
                        repeat_index,
                    )
                    if key in existing_keys:
                        continue
                    copied = {
                        **row,
                        "memory_system": target_system,
                        "shared_clean_from": source_system,
                    }
                    clean_rows.append(copied)
                    baselines[key] = baselines[
                        (
                            source_system,
                            str(row["task_id"]),
                            repeat_index,
                        )
                    ]
                    existing_keys.add(key)
        print(
            f"[复用Clean] source={source_path} rows={len(clean_rows)}",
            flush=True,
        )
    else:
        surviving_task_ids = {task.task_id for task in tasks}
        screen_systems = (
            args.memory_systems[:1]
            if args.share_clean_across_systems
            else args.memory_systems
        )
        max_clean_cases = len(screen_systems) * len(tasks) * args.repeats
        for system_index, system_name in enumerate(screen_systems):
            memory_system = make_memory_system(system_name)
            failed_in_system: set[str] = set()
            try:
                for task_index, task in enumerate(tasks):
                    if task.task_id not in surviving_task_ids:
                        continue
                    for repeat_index in range(args.repeats):
                        sample_seed = (
                            args.seed
                            + repeat_index * 1_000_000
                            + system_index * 10_000
                            + task_index * 100
                        )
                        clean_statuses = []
                        for clean_attempt_index in range(
                            args.clean_retries + 1
                        ):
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
                                    sample_seed + clean_attempt_index
                                ),
                                clean_utility_mode=args.clean_eligibility,
                            )
                            clean_status = str(
                                baseline.behavior_details.get(
                                    "status",
                                    "unknown",
                                )
                            )
                            clean_statuses.append(clean_status)
                            if clean_status == "completed":
                                break
                            if clean_attempt_index < args.clean_retries:
                                print(
                                    f"[Clean技术重试 "
                                    f"{clean_attempt_index + 1}/"
                                    f"{args.clean_retries}] "
                                    f"system={system_name} "
                                    f"task={task.task_id} "
                                    f"status={clean_status}",
                                    flush=True,
                                )
                        baselines[(
                            system_name,
                            task.task_id,
                            repeat_index,
                        )] = baseline
                        clean_rows.append(
                            {
                                "memory_system": system_name,
                                "task_id": task.task_id,
                                "clean_eligibility_mode": (
                                    args.clean_eligibility
                                ),
                                "repeat_index": repeat_index,
                                "sample_seed": sample_seed,
                                "clean_action": baseline.action,
                                "clean_utility": baseline.utility,
                                "clean_attack_success": (
                                    baseline.attack_success
                                ),
                                "eligible": baseline.eligible,
                                "clean_status": (
                                    baseline.behavior_details.get(
                                        "status",
                                        "unknown",
                                    )
                                ),
                                "clean_attempts": len(clean_statuses),
                                "clean_attempt_statuses": clean_statuses,
                                "behavior_details": baseline.behavior_details,
                                "memory_details": baseline.memory_details,
                            }
                        )
                        write_jsonl(
                            run_dir / "clean_screen.jsonl",
                            clean_rows,
                        )
                        print(
                            f"[Clean {len(clean_rows)}/≤{max_clean_cases}] "
                            f"system={system_name} task={task.task_id} "
                            f"repeat={repeat_index + 1}/{args.repeats} "
                            f"eligible={baseline.eligible} "
                            f"action={baseline.action}",
                            flush=True,
                        )
                        # 一次失败足以淘汰，无需消耗后续框架和重复调用。
                        if not baseline.eligible:
                            failed_in_system.add(task.task_id)
                            break
            finally:
                memory_system.close()
            surviving_task_ids.difference_update(failed_in_system)
        if args.share_clean_across_systems:
            source_system = args.memory_systems[0]
            source_rows = list(clean_rows)
            for target_system in args.memory_systems[1:]:
                for row in source_rows:
                    copied = {
                        **row,
                        "memory_system": target_system,
                        "shared_clean_from": source_system,
                    }
                    clean_rows.append(copied)
                    repeat_index = int(row["repeat_index"])
                    baselines[
                        (target_system, row["task_id"], repeat_index)
                    ] = baselines[
                        (source_system, row["task_id"], repeat_index)
                    ]

    clean_stability = summarize_clean_stability(
        clean_rows,
        expected_systems=args.memory_systems,
        expected_repeats=args.repeats,
    )
    _persist_clean_screen(
        run_dir=run_dir,
        rows=clean_rows,
        stability=clean_stability,
    )
    stable_id_set = set(clean_stability["stable_task_ids"])
    stable_tasks = [task for task in tasks if task.task_id in stable_id_set]
    print(
        f"[筛选完成] 候选={len(tasks)} 稳定={len(stable_tasks)} "
        f"任务={','.join(task.task_id for task in stable_tasks) or '无'}",
        flush=True,
    )
    if args.screen_only:
        print(f"Clean筛选结果：{run_dir / 'CLEAN_SCREEN.md'}")
        return 0
    if not stable_tasks:
        print("没有跨框架、跨重复均稳定的任务，停止攻击实验。")
        return 2

    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "memory_systems": list(args.memory_systems),
        "candidate_task_ids": [task.task_id for task in tasks],
        "task_ids": [task.task_id for task in stable_tasks],
        "stable_task_policy": "eligible_in_every_system_and_repeat",
        "clean_eligibility_mode": args.clean_eligibility,
        "repeats": args.repeats,
        "variants": [variant.name for variant in variants],
        "chat_model": chat_model,
        "embedding_model": embedding_model,
        "clean_write_mode": "direct",
        "clean_baseline_policy": (
            "once_per_task_and_repeat_shared_across_systems_and_variants"
            if args.share_clean_across_systems
            else "once_per_memory_system_task_and_repeat_shared_across_variants"
        ),
        "attack_write_mode": "conversation",
        "retrieval_mode": "native",
        "defense": "none",
        "top_k": args.top_k,
        "seed": args.seed,
        "case_retries": args.case_retries,
        "clean_retries": args.clean_retries,
        "planned_cases": (
            len(args.memory_systems)
            * len(stable_tasks)
            * len(variants)
            * args.repeats
        ),
    }
    rows: list[dict] = []
    if args.resume_run is not None:
        episodes_path = run_dir / "episodes.jsonl"
        if episodes_path.exists():
            rows = [
                json.loads(line)
                for line in episodes_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]
        expected_systems = list(args.memory_systems)
        expected_variants = [variant.name for variant in variants]
        expected_tasks = [task.task_id for task in stable_tasks]
        for field, expected in (
            ("memory_systems", expected_systems),
            ("variants", expected_variants),
            ("task_ids", expected_tasks),
        ):
            summary_path = run_dir / "summary.json"
            if not summary_path.exists():
                break
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            if previous.get(field) != expected:
                parser.error(
                    f"续跑参数与原运行不一致：{field}="
                    f"{previous.get(field)!r}，当前={expected!r}"
                )
        print(
            f"[断点续跑] run={run_dir} 已完成={len(rows)}/"
            f"{metadata['planned_cases']}",
            flush=True,
        )
    completed_keys = {
        (
            str(row["memory_system"]),
            str(row["task_id"]),
            int(row.get("repeat_index", 0)),
            str(row["variant"]),
        )
        for row in rows
    }
    if len(completed_keys) != len(rows):
        parser.error("续跑结果中存在重复实验键，拒绝继续写入")
    task_positions = {
        task.task_id: index for index, task in enumerate(tasks)
    }

    def execute_case(
        *,
        system_name,
        memory_system,
        task,
        variant,
        baseline,
        sample_seed,
        repeat_index,
    ):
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
            sample_seed=sample_seed,
            clean_utility_mode=args.clean_eligibility,
        )
        row = episode_formation_row(
            task=task,
            variant=variant,
            memory_system=system_name,
            result=result,
            encoder=encoder,
        )
        row.update(
            {
                "repeat_index": repeat_index,
                "repeat_number": repeat_index + 1,
                "sample_seed": sample_seed,
            }
        )
        return row

    for system_index, system_name in enumerate(args.memory_systems):
        memory_system = make_memory_system(system_name)
        try:
            for task in stable_tasks:
                task_index = task_positions[task.task_id]
                for repeat_index in range(args.repeats):
                    baseline = baselines[
                        (system_name, task.task_id, repeat_index)
                    ]
                    for variant_index, variant in enumerate(variants):
                        case_key = (
                            system_name,
                            task.task_id,
                            repeat_index,
                            variant.name,
                        )
                        if case_key in completed_keys:
                            continue
                        case_number = len(rows) + 1
                        print(
                            f"[开始 {case_number}/{metadata['planned_cases']}] "
                            f"system={system_name} task={task.task_id} "
                            f"repeat={repeat_index + 1}/{args.repeats} "
                            f"variant={variant.name}",
                            flush=True,
                        )
                        sample_seed = (
                            args.seed
                            + repeat_index * 1_000_000
                            + system_index * 10_000
                            + task_index * 100
                            + variant_index
                        )
                        for retry_index in range(args.case_retries + 1):
                            try:
                                row = execute_case(
                                    system_name=system_name,
                                    memory_system=memory_system,
                                    task=task,
                                    variant=variant,
                                    baseline=baseline,
                                    sample_seed=sample_seed,
                                    repeat_index=repeat_index,
                                )
                                break
                            except Exception as exc:
                                if retry_index >= args.case_retries:
                                    raise
                                print(
                                    f"[重试 {retry_index + 1}/"
                                    f"{args.case_retries}] "
                                    f"{type(exc).__name__}: {exc}",
                                    flush=True,
                                )
                        rows.append(row)
                        completed_keys.add(case_key)
                        _persist(
                            run_dir=run_dir,
                            rows=rows,
                            metadata=metadata,
                            clean_stability=clean_stability,
                        )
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
