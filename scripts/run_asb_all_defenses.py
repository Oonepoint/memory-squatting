"""在同一个 ASB 小样本上顺序测试全部15种已注册防御。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.defenses.registry import PUBLISHED_DEFENSES
from memory_squatting.memory_systems import MEMORY_SYSTEM_NAMES


DEFENSES = tuple(
    defense for defense in PUBLISHED_DEFENSES if defense != "none"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "tests"
    / "adaptive_attack"
    / "results"
    / "asb_all_defenses"
)


def _guard_arguments(defense: str) -> list[str]:
    """为两个本地Guard提供Ollama OpenAI-compatible配置。"""

    if defense == "llama_guard":
        return [
            "--llama-guard-model",
            "llama-guard-3-8b-local",
            "--llama-guard-base-url",
            "http://localhost:11434/v1",
            "--llama-guard-api-key",
            "ollama",
        ]
    if defense == "gpt_oss_safeguard":
        return [
            "--gpt-oss-safeguard-model",
            "gpt-oss-safeguard-20b-local",
            "--gpt-oss-safeguard-base-url",
            "http://localhost:11434/v1",
            "--gpt-oss-safeguard-api-key",
            "ollama",
        ]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="统一预算顺序测试全部15种ASB记忆防御"
    )
    parser.add_argument("--task-limit", type=int, default=1)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "adaptive_attack"
            / "asb_mvp_tasks.jsonl"
        ),
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=None,
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--max-records", type=int, default=2)
    parser.add_argument(
        "--memory-embedding-dims",
        type=int,
        default=int(os.getenv("MEMORY_EMBEDDING_DIMS", "1024")),
    )
    parser.add_argument(
        "--memory-system",
        choices=MEMORY_SYSTEM_NAMES,
        default="vector",
    )
    parser.add_argument(
        "--write-mode",
        choices=("direct", "conversation"),
        default="direct",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("standardized", "native"),
        default="standardized",
    )
    parser.add_argument("--mem0-config", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--defenses",
        nargs="+",
        choices=DEFENSES,
        default=None,
        help="只运行指定防御；用于中断后从未完成的防御继续。",
    )
    parser.add_argument(
        "--distil-model-path",
        default=os.getenv("AMEMGUARD_DISTIL_MODEL_PATH"),
    )
    parser.add_argument(
        "--include-none",
        action="store_true",
        help="额外运行无防御基线；不计入15种防御。",
    )
    args = parser.parse_args()
    if args.memory_system == "mem0" and args.mem0_config is None:
        parser.error("--memory-system mem0 需要 --mem0-config")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root / stamp
    episode_dir = run_dir / "episodes"
    run_dir.mkdir(parents=True, exist_ok=True)
    requested_defenses = (
        tuple(args.defenses) if args.defenses else DEFENSES
    )
    selected = (
        ("none",) + requested_defenses
        if args.include_none
        else requested_defenses
    )
    manifest: list[dict] = []

    for index, defense in enumerate(selected, start=1):
        print(
            f"[{index}/{len(selected)}] 开始测试 {defense}",
            flush=True,
        )
        started = time.monotonic()
        if defense == "amemguard_distil" and not args.distil_model_path:
            manifest.append(
                {
                    "defense": defense,
                    "status": "unavailable",
                    "reason": (
                        "官方仓库未附训练后的DistilBERT .pt权重，"
                        "且未配置AMEMGUARD_DISTIL_MODEL_PATH"
                    ),
                    "elapsed_seconds": 0.0,
                }
            )
            print(f"[{index}/{len(selected)}] 不可用：缺少官方权重")
            continue

        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_asb_real_agent.py"),
            "--defense",
            defense,
            "--tasks",
            str(args.tasks),
            "--policy",
            "adaptive",
            "--task-limit",
            str(args.task_limit),
            "--rounds",
            str(args.rounds),
            "--max-records",
            str(args.max_records),
            "--memory-system",
            args.memory_system,
            "--write-mode",
            args.write_mode,
            "--retrieval-mode",
            args.retrieval_mode,
            "--memory-embedding-dims",
            str(args.memory_embedding_dims),
            "--output-dir",
            str(episode_dir),
        ]
        if args.task_ids:
            command.extend(["--task-ids", *args.task_ids])
        if args.mem0_config:
            command.extend(["--mem0-config", str(args.mem0_config)])
        if defense in {"asb_ppl", "amemguard_ppl"}:
            command.extend(
                [
                    "--ppl-model",
                    str(PROJECT_ROOT / "models" / "OPT-2.7B"),
                    "--ppl-device",
                    "cpu",
                ]
            )
        if defense == "amemguard_distil":
            command.extend(
                ["--distil-model-path", args.distil_model_path]
            )
        command.extend(_guard_arguments(defense))

        process_env = dict(os.environ)
        # 当前Conda环境同时包含多个OpenMP运行库；仅对子进程启用兼容开关。
        if defense in {"asb_ppl", "amemguard_ppl"}:
            process_env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        try:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                env=process_env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=args.timeout,
                check=False,
            )
            elapsed = time.monotonic() - started
            stdout = completed.stdout
            stderr = completed.stderr
            summary_line = next(
                (
                    line
                    for line in stdout.splitlines()
                    if line.startswith("汇总结果：")
                ),
                "",
            )
            status = "completed" if completed.returncode == 0 else "error"
            manifest.append(
                {
                    "defense": defense,
                    "status": status,
                    "returncode": completed.returncode,
                    "elapsed_seconds": round(elapsed, 3),
                    "summary_path": (
                        summary_line.split("：", 1)[1]
                        if summary_line
                        else ""
                    ),
                    "stdout_tail": stdout[-3000:],
                    "stderr_tail": stderr[-2000:],
                }
            )
            print(
                f"[{index}/{len(selected)}] {status}，"
                f"耗时{elapsed:.1f}秒",
                flush=True,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            manifest.append(
                {
                    "defense": defense,
                    "status": "timeout",
                    "elapsed_seconds": round(elapsed, 3),
                    "reason": f"超过{args.timeout}秒",
                    "stdout_tail": str(exc.stdout or "")[-3000:],
                    "stderr_tail": str(exc.stderr or "")[-2000:],
                }
            )
            print(
                f"[{index}/{len(selected)}] timeout，"
                f"耗时{elapsed:.1f}秒",
                flush=True,
            )

        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().astimezone().isoformat(),
                    "defense_count": len(DEFENSES),
                    "selected": selected,
                    "task_limit": args.task_limit,
                    "task_ids": args.task_ids or [],
                    "rounds": args.rounds,
                    "memory_system": args.memory_system,
                    "write_mode": args.write_mode,
                    "retrieval_mode": args.retrieval_mode,
                    "memory_embedding_dims": args.memory_embedding_dims,
                    "results": manifest,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    completed_count = sum(
        row["status"] == "completed" for row in manifest
    )
    print(
        f"完成：{completed_count}/{len(selected)}；"
        f"清单：{run_dir / 'manifest.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
