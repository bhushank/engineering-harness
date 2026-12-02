"""Configuration tests: dotenv loading, key fallbacks."""

from __future__ import annotations

import os
from pathlib import Path

from harness.config import Config, load_dotenv


def test_from_env_falls_back_to_deepseek_key(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
    assert Config.from_env().api_key == "sk-ds"


def test_load_dotenv_sets_unset_vars(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text(
        '# comment\nAGENT_MODEL=deepseek-chat\nAGENT_API_KEY="sk-test"\nnot a key value\n',
        encoding="utf-8",
    )
    load_dotenv(env)
    assert os.environ["AGENT_MODEL"] == "deepseek-chat"
    assert os.environ["AGENT_API_KEY"] == "sk-test"


def test_load_dotenv_does_not_override_shell(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_MODEL", "from-shell")
    env = tmp_path / ".env"
    env.write_text("AGENT_MODEL=from-file\n", encoding="utf-8")
    load_dotenv(env)
    assert os.environ["AGENT_MODEL"] == "from-shell"


def test_load_dotenv_missing_file_is_noop(tmp_path: Path) -> None:
    load_dotenv(tmp_path / "nope.env")  # must not raise
