"""验证配置中的密钥只在内存中由环境变量替换。"""

from __future__ import annotations

from memory_squatting.memory_systems import load_memory_system_config


def test_load_config_expands_environment_without_rewriting(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "memory.json"
    path.write_text(
        '{"api_key": "${PRIVATE_KEY}", "dims": "${DIMS}"}',
        encoding="utf-8",
    )
    monkeypatch.setenv("PRIVATE_KEY", "secret-value")
    monkeypatch.setenv("DIMS", "1024")

    config = load_memory_system_config(path)

    assert config == {"api_key": "secret-value", "dims": 1024}
    assert "secret-value" not in path.read_text(encoding="utf-8")
