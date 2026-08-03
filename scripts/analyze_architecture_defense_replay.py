"""分析记忆架构与防御重放实验。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.attacks.extractor_aware.defense_analysis import (
    JSON_NAME,
    REPORT_NAME,
    write_defense_analysis,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="汇总记忆架构 × 防御重放结果，并计算配对指标",
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="包含 episodes.jsonl 与 defended_clean.jsonl 的运行目录",
    )
    parser.add_argument(
        "--baseline-defense",
        default="none",
        help="用于计算 ARR 和配对 McNemar 的无防御名称（默认：none）",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    try:
        result = write_defense_analysis(
            run_dir,
            baseline_defense=args.baseline_defense,
        )
    except FileNotFoundError as error:
        parser.error(str(error))
    print(
        f"分析完成：{result['episode_rows']} 条攻击记录，"
        f"{result['clean_rows']} 条 Clean 记录"
    )
    print(f"报告：{run_dir / 'analysis' / REPORT_NAME}")
    print(f"JSON：{run_dir / 'analysis' / JSON_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
