"""Typed configuration, read once from the environment."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4.1-mini"

DEFAULT_SYSTEM = """\
You are a compact ReAct agent running inside a harness.

Rules:
- Use the provided tools when they are needed to answer correctly.
- Never invent tool output; wait for the observation.
- If a tool returns an error, read it and either fix the call or explain the failure.
- When you have enough information, answer in plain text without calling a tool.
- Keep narration to one or two sentences before each action.
"""


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


class Config(BaseModel):
    """Everything the harness needs to know, in one object."""

    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    system: str = DEFAULT_SYSTEM

    max_steps: int = Field(default=8, ge=1, le=100)
    max_tokens: int = Field(default=20_000, ge=1_000)
    max_seconds: float = Field(default=120.0, gt=0)

    tool_output_chars: int = Field(default=4_000, ge=200)
    workspace: Path = Field(default_factory=Path.cwd)

    @classmethod
    def from_env(cls, workspace: Path | None = None) -> Config:
        return cls(
            model=os.environ.get("AGENT_MODEL", DEFAULT_MODEL),
            base_url=os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            api_key=os.environ.get("AGENT_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
            max_steps=_env_int("AGENT_MAX_STEPS", 8),
            max_tokens=_env_int("AGENT_MAX_TOKENS", 20_000),
            max_seconds=_env_float("AGENT_MAX_SECONDS", 120.0),
            tool_output_chars=_env_int("AGENT_TOOL_OUTPUT_CHARS", 4_000),
            workspace=workspace or Path.cwd(),
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)
