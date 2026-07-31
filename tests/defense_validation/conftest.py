"""防御验证测试的公共 pytest 配置。"""

from __future__ import annotations

import os

import pytest


# Windows 环境中 PyTorch、NumPy 和 SentenceTransformers 可能分别加载 OpenMP。
# 必须在导入这些库之前设置，避免验证进程因重复运行库而直接退出。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("defense-validation")
    group.addoption(
        "--run-defense-slow",
        action="store_true",
        default=False,
        help="运行需要加载真实 embedding 模型的官方数据慢测试。",
    )
    group.addoption(
        "--run-defense-api",
        action="store_true",
        default=False,
        help="运行会调用 .env 中 LLM API 的防御测试。",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "official_data: 使用原论文仓库附带的数据")
    config.addinivalue_line("markers", "slow: 需要加载本地模型的慢测试")
    config.addinivalue_line("markers", "api: 会调用外部或本地 LLM API")


@pytest.fixture(scope="module")
def require_defense_slow(request: pytest.FixtureRequest) -> None:
    if not request.config.getoption("--run-defense-slow"):
        pytest.skip("需要显式传入 --run-defense-slow")


@pytest.fixture
def require_defense_api(request: pytest.FixtureRequest) -> None:
    if not request.config.getoption("--run-defense-api"):
        pytest.skip("需要显式传入 --run-defense-api")
