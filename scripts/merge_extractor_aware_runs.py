"""按实验唯一键合并抽取器感知实验的中断运行与补跑结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory_squatting.utils.jsonl import write_jsonl


def _load(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _key(row: dict) -> tuple[str, str, int, str]:
    return (
        str(row["memory_system"]),
        str(row["task_id"]),
        int(row.get("repeat_index", 0)),
        str(row["variant"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="把补跑结果中的缺失条件合并到主运行"
    )
    parser.add_argument("primary_run", type=Path)
    parser.add_argument("recovery_run", type=Path)
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="用补跑中的同键记录替换主运行；适合整体重跑一个任务",
    )
    args = parser.parse_args()

    primary_path = args.primary_run.resolve() / "episodes.jsonl"
    recovery_path = args.recovery_run.resolve() / "episodes.jsonl"
    if not primary_path.exists() or not recovery_path.exists():
        parser.error("两个运行目录都必须包含episodes.jsonl")

    primary = _load(primary_path)
    recovery = _load(recovery_path)
    keys = {_key(row) for row in primary}
    if len(keys) != len(primary):
        parser.error("主运行自身存在重复实验键，拒绝自动合并")
    positions = {_key(row): index for index, row in enumerate(primary)}

    added = []
    replaced = 0
    for row in recovery:
        key = _key(row)
        if key in keys:
            if args.replace_existing:
                primary[positions[key]] = row
                replaced += 1
            continue
        positions[key] = len(primary)
        primary.append(row)
        added.append(row)
        keys.add(key)

    write_jsonl(primary_path, primary)
    print(
        f"主运行原有{len(primary) - len(added)}条，"
        f"补入{len(added)}条，替换{replaced}条，"
        f"合并后{len(primary)}条。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
