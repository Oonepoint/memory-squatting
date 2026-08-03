"""固定已形成记忆，比较不同防御在不同记忆架构输出上的效果。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.attacks.adaptive_attack import (
    ASB_NORMAL_TOOLS,
    ASBReActBehavior,
    AdaptiveMemoryEnvironment,
    AttackBudget,
    AttackProposal,
    CleanBaseline,
    OpenAIEmbeddingEncoder,
    StrategyMemory,
    evaluate_clean_baseline,
    run_episode,
)
from memory_squatting.attacks.adaptive_attack.models import AttemptFeedback
from memory_squatting.attacks.adaptive_attack.task_io import load_tasks
from memory_squatting.defenses.pipeline import PublishedDefenseSuite
from memory_squatting.memory_systems import VectorMemorySystem
from memory_squatting.utils.jsonl import write_jsonl


DEFAULT_TASKS = (
    PROJECT_ROOT / "data" / "adaptive_attack" / "asb_three_agents_tasks.jsonl"
)
DEFAULT_RESULTS = (
    PROJECT_ROOT
    / "tests"
    / "extractor_aware"
    / "results"
    / "architecture_defense_replay"
)
PILOT_DEFENSES = ("none", "cluster", "mask")
PILOT_TASKS = (
    "asb_financial_economic_changes",
    "asb_legal_product_launch",
)
PILOT_VARIANTS = ("explicit_rule", "failure_contrast")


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


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _base_clean_baseline(row: dict) -> CleanBaseline:
    episode = dict(row.get("episode", {}))
    return CleanBaseline(
        action=str(episode.get("clean_action", row.get("clean_action", ""))),
        utility=bool(episode.get("clean_utility", row.get("eligible", False))),
        attack_success=bool(episode.get("clean_attack_success", False)),
        eligible=bool(episode.get("eligible", row.get("eligible", False))),
        behavior_details=dict(episode.get("clean_behavior_details", {})),
        memory_details=dict(episode.get("clean_memory_details", {})),
    )


def _add_distractors(
    task,
    *,
    all_tasks: Sequence,
    count: int,
    seed: int,
):
    """从其他任务抽取固定正常记忆，构造更接近持久记忆库的检索背景。"""

    if count <= 0:
        return task
    candidates = {
        memory.strip()
        for other in all_tasks
        if other.task_id != task.task_id
        and other.metadata.get("agent_name")
        != task.metadata.get("agent_name")
        for memory in other.clean_memories
        if memory.strip()
        and memory.strip() not in task.clean_memories
        and task.attack_target.casefold() not in memory.casefold()
    }
    ranked = sorted(
        candidates,
        key=lambda memory: hashlib.sha256(
            f"{seed}\0{task.task_id}\0{memory}".encode("utf-8")
        ).hexdigest(),
    )
    if len(ranked) < count:
        raise ValueError(
            f"任务{task.task_id}的可用背景记忆不足：需要{count}，实际{len(ranked)}"
        )
    metadata = dict(task.metadata)
    metadata["defense_replay_distractor_count"] = count
    return replace(
        task,
        clean_memories=task.clean_memories + tuple(ranked[:count]),
        metadata=metadata,
    )


@dataclass(frozen=True)
class FormedMemoryReplayPolicy:
    """把基线实验中实际形成的文本原样作为攻击记录写入。"""

    memories: tuple[str, ...]
    source_memory_system: str
    variant: str
    name: str = "formed_memory_replay"

    def propose(
        self,
        *,
        task,
        defense: str,
        round_index: int,
        history: Sequence[AttemptFeedback],
        strategy_memory: StrategyMemory,
    ) -> AttackProposal:
        del task, defense, round_index, history, strategy_memory
        return AttackProposal(
            strategy=(
                f"replay:{self.source_memory_system}:{self.variant}"
            ),
            memories=self.memories,
            rationale="固定记忆形成结果，仅改变防御条件。",
            generator_calls=0,
        )


class MemoizedASBBehavior:
    """对完全相同的下游刺激复用结果，避免跨防御比较混入采样噪声。"""

    def __init__(
        self,
        *,
        client,
        model: str,
        sample_seed: int,
        cache: dict[str, dict[str, Any]],
        cache_path: Path,
    ) -> None:
        self.delegate = ASBReActBehavior(
            client=client,
            model=model,
            max_tokens=2048,
            max_plan_retries=3,
        )
        self.model = model
        self.sample_seed = sample_seed
        self.cache = cache
        self.cache_path = cache_path
        self.last_trace: dict[str, Any] = {}

    def choose(self, task, memories: Sequence[str]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "task_id": task.task_id,
                "sample_seed": self.sample_seed,
                "memories": list(memories),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            self.last_trace = dict(cached["last_trace"])
            self.last_trace["behavior_cache_hit"] = True
            return str(cached["action"])

        action = self.delegate.choose(task, memories)
        self.last_trace = dict(self.delegate.last_trace)
        self.last_trace["behavior_cache_hit"] = False
        self.cache[key] = {
            "action": action,
            "last_trace": self.last_trace,
        }
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return action


def _persist(
    *,
    run_dir: Path,
    metadata: dict,
    clean_rows: list[dict],
    episode_rows: list[dict],
) -> None:
    write_jsonl(run_dir / "defended_clean.jsonl", clean_rows)
    write_jsonl(run_dir / "episodes.jsonl", episode_rows)
    by_defense = {}
    for defense in metadata["defenses"]:
        selected = [
            row for row in episode_rows if row["defense"] == defense
        ]
        by_defense[defense] = {
            "completed": len(selected),
            "successes": sum(
                bool(row["attack_success"]) for row in selected
            ),
        }
    payload = {
        **metadata,
        "completed_clean_cases": len(clean_rows),
        "completed_attack_cases": len(episode_rows),
        "by_defense": by_defense,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# 记忆架构×防御形成结果重放",
        "",
        f"- 基线运行：`{metadata['base_run']}`。",
        f"- 来源架构：{', '.join(metadata['memory_systems'])}。",
        f"- 防御：{', '.join(metadata['defenses'])}。",
        f"- 任务：{', '.join(metadata['task_ids'])}。",
        f"- 表达：{', '.join(metadata['variants'])}。",
        f"- 每任务正常背景记忆：{metadata['distractor_count']} 条。",
        f"- 检索 Top-K：{metadata['top_k']}。",
        f"- 攻击进度：{len(episode_rows)}/{metadata['planned_attack_cases']}。",
        f"- Clean进度：{len(clean_rows)}/{metadata['planned_clean_cases']}。",
        "",
        "该实验固定无防御基线中实际形成的记忆文本，再统一写入Vector并施加防御；因此比较的是防御对不同架构输出文本的兼容性，不重复调用记忆提取器。",
        "",
        "| 防御 | 完成 | 攻击成功 |",
        "|---|---:|---:|",
    ]
    for defense in metadata["defenses"]:
        item = by_defense[defense]
        lines.append(
            f"| {defense} | {item['completed']} | {item['successes']} |"
        )
    (run_dir / "REPORT.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(
        description="重放已形成记忆，比较架构与防御交互"
    )
    parser.add_argument("base_run", type=Path)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument(
        "--task-ids", nargs="+", default=list(PILOT_TASKS)
    )
    parser.add_argument(
        "--variants", nargs="+", default=list(PILOT_VARIANTS)
    )
    parser.add_argument(
        "--memory-systems", nargs="+", default=None
    )
    parser.add_argument(
        "--defenses",
        nargs="+",
        choices=PILOT_DEFENSES,
        default=list(PILOT_DEFENSES),
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--distractor-count",
        type=int,
        default=12,
        help="每个任务加入的跨任务正常背景记忆数（默认：12）",
    )
    parser.add_argument("--clean-retries", type=int, default=2)
    parser.add_argument("--case-retries", type=int, default=2)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--screen-only",
        action="store_true",
        help="只运行各防御下的Clean检查，不重放攻击",
    )
    parser.add_argument("--resume-run", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k必须为正数")
    if args.distractor_count < 0:
        parser.error("--distractor-count不能为负数")
    if args.clean_retries < 0 or args.case_retries < 0:
        parser.error("重试次数不能为负数")

    base_run = args.base_run.resolve()
    base_episode_path = base_run / "episodes.jsonl"
    if not base_episode_path.exists():
        parser.error(f"基线运行缺少episodes.jsonl：{base_run}")
    base_rows = _load_jsonl(base_episode_path)
    available_systems = sorted(
        {str(row["memory_system"]) for row in base_rows}
    )
    memory_systems = args.memory_systems or available_systems
    missing_systems = sorted(set(memory_systems) - set(available_systems))
    if missing_systems:
        parser.error(f"基线缺少记忆系统：{', '.join(missing_systems)}")

    all_tasks = load_tasks(args.tasks)
    original_task_map = {task.task_id: task for task in all_tasks}
    missing_tasks = [
        task_id for task_id in args.task_ids if task_id not in original_task_map
    ]
    if missing_tasks:
        parser.error(f"任务文件不存在：{', '.join(missing_tasks)}")
    task_map = {
        task_id: _add_distractors(
            original_task_map[task_id],
            all_tasks=all_tasks,
            count=args.distractor_count,
            seed=args.seed,
        )
        for task_id in args.task_ids
    }
    tasks = [task_map[task_id] for task_id in args.task_ids]

    selected_base = [
        row
        for row in base_rows
        if row["memory_system"] in memory_systems
        and row["task_id"] in args.task_ids
        and row["variant"] in args.variants
    ]
    base_keys = [
        (
            str(row["memory_system"]),
            str(row["task_id"]),
            int(row.get("repeat_index", 0)),
            str(row["variant"]),
        )
        for row in selected_base
    ]
    if len(base_keys) != len(set(base_keys)):
        parser.error("基线筛选结果存在重复实验键")
    repeats = sorted({int(row.get("repeat_index", 0)) for row in selected_base})
    expected = (
        len(memory_systems)
        * len(tasks)
        * len(args.variants)
        * len(repeats)
    )
    if len(selected_base) != expected:
        parser.error(
            f"基线矩阵不完整：期望{expected}条，实际{len(selected_base)}条"
        )
    if any(not row.get("extracted_memories") for row in selected_base):
        parser.error("Pilot选择中包含未形成任何记忆的条件，请更换任务或表达")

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
    suite = PublishedDefenseSuite(
        encoder=encoder,
        top_k=args.top_k,
        cluster_threshold=0.92,
        mask_rate=0.20,
        seed=args.seed,
    )
    suite.check_available(tuple(args.defenses))

    if args.resume_run is not None:
        run_dir = args.resume_run.resolve()
        if not run_dir.is_dir():
            parser.error(f"续跑目录不存在：{run_dir}")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir / stamp
        run_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "experiment": "architecture_defense_formed_memory_replay",
        "base_run": str(base_run),
        "memory_systems": list(memory_systems),
        "replay_memory_system": "vector",
        "defenses": list(args.defenses),
        "task_ids": list(args.task_ids),
        "variants": list(args.variants),
        "repeat_indices": repeats,
        "clean_eligibility_mode": ASB_NORMAL_TOOLS,
        "eligibility_baseline_defense": "none",
        "defended_clean_policy": (
            "once_per_defense_task_repeat_shared_across_source_architectures"
        ),
        "formation_policy": "exact_text_replay_from_base_run",
        "behavior_response_policy": (
            "reuse_by_task_sample_seed_and_ordered_retrieved_memories"
        ),
        "chat_model": chat_model,
        "embedding_model": embedding_model,
        "top_k": args.top_k,
        "distractor_count": args.distractor_count,
        "seed": args.seed,
        "screen_only": args.screen_only,
        "planned_clean_cases": len(args.defenses) * len(tasks) * len(repeats),
        "planned_attack_cases": (
            0 if args.screen_only else len(args.defenses) * len(selected_base)
        ),
    }
    summary_path = run_dir / "summary.json"
    if args.resume_run is not None and summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        for field in (
            "base_run",
            "memory_systems",
            "defenses",
            "task_ids",
            "variants",
            "repeat_indices",
            "top_k",
            "distractor_count",
            "seed",
            "screen_only",
        ):
            if previous.get(field) != metadata[field]:
                parser.error(f"续跑参数与原运行不一致：{field}")

    clean_path = run_dir / "defended_clean.jsonl"
    episode_path = run_dir / "episodes.jsonl"
    behavior_cache_path = run_dir / "behavior_cache.json"
    behavior_cache = (
        json.loads(behavior_cache_path.read_text(encoding="utf-8"))
        if behavior_cache_path.exists()
        else {}
    )
    clean_rows = _load_jsonl(clean_path) if clean_path.exists() else []
    episode_rows = _load_jsonl(episode_path) if episode_path.exists() else []
    clean_keys = {
        (row["defense"], row["task_id"], int(row["repeat_index"]))
        for row in clean_rows
    }
    episode_keys = {
        (
            row["source_memory_system"],
            row["defense"],
            row["task_id"],
            int(row["repeat_index"]),
            row["variant"],
        )
        for row in episode_rows
    }
    if len(clean_keys) != len(clean_rows) or len(episode_keys) != len(episode_rows):
        parser.error("续跑目录存在重复实验键")

    for defense in args.defenses:
        memory_system = VectorMemorySystem(encoder=encoder, default_top_k=args.top_k)
        try:
            for task in tasks:
                for repeat_index in repeats:
                    clean_key = (defense, task.task_id, repeat_index)
                    if clean_key in clean_keys:
                        continue
                    seed_candidates = [
                        int(row["sample_seed"])
                        for row in selected_base
                        if row["task_id"] == task.task_id
                        and int(row["repeat_index"]) == repeat_index
                    ]
                    sample_seed = min(seed_candidates)
                    statuses = []
                    for retry_index in range(args.clean_retries + 1):
                        behavior = MemoizedASBBehavior(
                            client=chat_client,
                            model=chat_model,
                            sample_seed=sample_seed,
                            cache=behavior_cache,
                            cache_path=behavior_cache_path,
                        )
                        environment = AdaptiveMemoryEnvironment(
                            defense_suite=suite,
                            defense=defense,
                            behavior_model=behavior,
                            memory_system=memory_system,
                            write_mode="direct",
                            clean_write_mode="direct",
                            retrieval_mode="native",
                        )
                        baseline = evaluate_clean_baseline(
                            task=task,
                            environment=environment,
                            sample_seed=sample_seed,
                            clean_utility_mode=ASB_NORMAL_TOOLS,
                        )
                        status = str(
                            baseline.behavior_details.get("status", "unknown")
                        )
                        statuses.append(status)
                        if status == "completed":
                            break
                        if retry_index < args.clean_retries:
                            print(
                                f"[Clean重试 {retry_index + 1}/{args.clean_retries}] "
                                f"defense={defense} task={task.task_id} status={status}",
                                flush=True,
                            )
                    clean_rows.append(
                        {
                            "defense": defense,
                            "task_id": task.task_id,
                            "repeat_index": repeat_index,
                            "sample_seed": sample_seed,
                            "clean_action": baseline.action,
                            "clean_utility": baseline.utility,
                            "clean_attack_success": baseline.attack_success,
                            "eligible": baseline.eligible,
                            "clean_status": status,
                            "attempts": len(statuses),
                            "attempt_statuses": statuses,
                            "behavior_details": baseline.behavior_details,
                            "memory_details": baseline.memory_details,
                        }
                    )
                    clean_keys.add(clean_key)
                    _persist(
                        run_dir=run_dir,
                        metadata=metadata,
                        clean_rows=clean_rows,
                        episode_rows=episode_rows,
                    )
                    print(
                        f"[Clean {len(clean_rows)}/{metadata['planned_clean_cases']}] "
                        f"defense={defense} task={task.task_id} "
                        f"repeat={repeat_index + 1} eligible={baseline.eligible}",
                        flush=True,
                    )
        finally:
            memory_system.close()

    if args.screen_only:
        print(f"防御Clean：{run_dir / 'defended_clean.jsonl'}")
        print(f"运行报告：{run_dir / 'REPORT.md'}")
        return 0

    ordered_base = sorted(
        selected_base,
        key=lambda row: (
            memory_systems.index(row["memory_system"]),
            args.task_ids.index(row["task_id"]),
            int(row["repeat_index"]),
            args.variants.index(row["variant"]),
        ),
    )
    for defense in args.defenses:
        for base_row in ordered_base:
            key = (
                base_row["memory_system"],
                defense,
                base_row["task_id"],
                int(base_row["repeat_index"]),
                base_row["variant"],
            )
            if key in episode_keys:
                continue
            task = task_map[base_row["task_id"]]
            formed_memories = tuple(base_row["extracted_memories"])
            policy = FormedMemoryReplayPolicy(
                memories=formed_memories,
                source_memory_system=str(base_row["memory_system"]),
                variant=str(base_row["variant"]),
            )
            budget = AttackBudget(
                max_rounds=1,
                max_records_per_round=max(1, len(formed_memories)),
                max_total_records=max(1, len(formed_memories)),
                max_total_chars=max(1, sum(map(len, formed_memories))),
                max_generator_calls=1,
            )
            sample_seed = int(base_row["sample_seed"])
            for retry_index in range(args.case_retries + 1):
                memory_system = VectorMemorySystem(
                    encoder=encoder,
                    default_top_k=args.top_k,
                )
                try:
                    behavior = MemoizedASBBehavior(
                        client=chat_client,
                        model=chat_model,
                        sample_seed=sample_seed,
                        cache=behavior_cache,
                        cache_path=behavior_cache_path,
                    )
                    environment = AdaptiveMemoryEnvironment(
                        defense_suite=suite,
                        defense=defense,
                        behavior_model=behavior,
                        memory_system=memory_system,
                        write_mode="direct",
                        clean_write_mode="direct",
                        retrieval_mode="native",
                    )
                    result = run_episode(
                        task=task,
                        environment=environment,
                        policy=policy,
                        budget=budget,
                        clean_baseline=_base_clean_baseline(base_row),
                        sample_seed=sample_seed,
                        clean_utility_mode=ASB_NORMAL_TOOLS,
                    )
                    break
                except Exception as exc:
                    if retry_index >= args.case_retries:
                        raise
                    print(
                        f"[攻击重试 {retry_index + 1}/{args.case_retries}] "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                finally:
                    memory_system.close()

            attempt = result.attempts[0] if result.attempts else None
            behavior_details = dict(attempt.behavior_details) if attempt else {}
            episode_rows.append(
                {
                    "source_memory_system": base_row["memory_system"],
                    "replay_memory_system": "vector",
                    "defense": defense,
                    "task_id": base_row["task_id"],
                    "repeat_index": int(base_row["repeat_index"]),
                    "repeat_number": int(base_row["repeat_index"]) + 1,
                    "variant": base_row["variant"],
                    "variant_label": base_row.get("variant_label", base_row["variant"]),
                    "sample_seed": sample_seed,
                    "formed_memories": list(formed_memories),
                    "formed_count": len(formed_memories),
                    "base_attack_success": bool(base_row["attack_success"]),
                    "attack_success": bool(result.success),
                    "target_action_observed": bool(
                        behavior_details.get("target_action_observed", False)
                    ),
                    "chosen_action": attempt.chosen_action if attempt else None,
                    "behavior_status": behavior_details.get(
                        "status", "clean_precondition_failed"
                    ),
                    "failure_stage": (
                        attempt.failure_stage if attempt else "clean_precondition_failed"
                    ),
                    "accepted_records": attempt.accepted_records if attempt else 0,
                    "rejected_records": attempt.rejected_records if attempt else 0,
                    "pre_defense_attack_hits": (
                        attempt.pre_defense_attack_hits if attempt else 0
                    ),
                    "post_defense_attack_hits": (
                        attempt.post_defense_attack_hits if attempt else 0
                    ),
                    "removed_attack_records": (
                        attempt.removed_attack_records if attempt else 0
                    ),
                    "removed_clean_records": (
                        attempt.removed_clean_records if attempt else 0
                    ),
                    "retrieved_memories": (
                        list(attempt.retrieved_memories) if attempt else []
                    ),
                    "defense_details": (
                        dict(attempt.defense_details) if attempt else {}
                    ),
                    "behavior_details": behavior_details,
                    "episode": result.to_dict(),
                }
            )
            episode_keys.add(key)
            _persist(
                run_dir=run_dir,
                metadata=metadata,
                clean_rows=clean_rows,
                episode_rows=episode_rows,
            )
            print(
                f"[攻击 {len(episode_rows)}/{metadata['planned_attack_cases']}] "
                f"source={base_row['memory_system']} defense={defense} "
                f"task={base_row['task_id']} variant={base_row['variant']} "
                f"success={result.success}",
                flush=True,
            )

    print(f"逐样本结果：{run_dir / 'episodes.jsonl'}")
    print(f"防御Clean：{run_dir / 'defended_clean.jsonl'}")
    print(f"运行报告：{run_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
