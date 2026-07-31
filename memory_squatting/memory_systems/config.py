"""记忆系统配置文件加载与环境变量替换。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any


_ENV_PATTERN = re.compile(r"^\$\{([A-Z][A-Z0-9_]*)\}$")


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if not isinstance(value, str):
        return value
    match = _ENV_PATTERN.fullmatch(value)
    if match is None:
        return value
    name = match.group(1)
    resolved = os.getenv(name, "").strip()
    if not resolved:
        raise ValueError(f"记忆系统配置引用了未设置的环境变量：{name}")
    # 允许用环境变量提供整数、浮点数或布尔值；密钥和模型名仍保持字符串。
    try:
        return json.loads(resolved)
    except json.JSONDecodeError:
        return resolved


def load_memory_system_config(path: Path) -> dict[str, Any]:
    """加载JSON配置，且不把替换后的密钥写回磁盘。"""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("记忆系统配置顶层必须是JSON对象")
    return _expand(value)


__all__ = ["load_memory_system_config"]
