"""Load policies from TOML files, and resolve ``--policy`` values.

TOML keeps custom modes out of code:

    name = "docs-only"
    default = "deny"

    [[rules]]
    tool = "read_*"
    decision = "allow"

    [[rules]]
    tool = "write_file"
    args = { path_prefix = "docs/*" }
    decision = "ask"
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.policy.presets import BUILTIN
from harness.policy.types import Decision, Policy, PolicyError, Rule, ToolRisk


class _RuleModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str = "*"
    decision: Decision = "allow"
    risk: list[ToolRisk] = Field(default_factory=list)
    args: dict[str, str] = Field(default_factory=dict)
    reason: str = ""


class _PolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    default: Decision = "deny"
    description: str = ""
    system_suffix: str = ""
    rules: list[_RuleModel] = Field(default_factory=list)


def policy_from_dict(data: dict[str, Any], *, source: str = "<memory>") -> Policy:
    """Validate a parsed TOML document and convert it to the runtime dataclass."""
    try:
        model = _PolicyModel.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"invalid policy in {source}:\n{exc}") from exc
    return Policy(
        name=model.name,
        default=model.default,
        description=model.description,
        system_suffix=model.system_suffix,
        rules=tuple(
            Rule(
                tool=rule.tool,
                decision=rule.decision,
                risk=tuple(rule.risk),
                args=dict(rule.args),
                reason=rule.reason,
            )
            for rule in model.rules
        ),
    )


def load_policy_file(path: str | Path) -> Policy:
    file = Path(path)
    try:
        raw = file.read_bytes()
    except OSError as exc:
        raise PolicyError(f"cannot read policy file {str(file)!r}: {exc}") from exc
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise PolicyError(f"invalid TOML in {str(file)!r}: {exc}") from exc
    return policy_from_dict(data, source=str(file))


def resolve_policy(name_or_path: str) -> Policy:
    """A built-in name, or a path to a ``.toml`` policy file."""
    if name_or_path in BUILTIN:
        return BUILTIN[name_or_path]
    path = Path(name_or_path)
    if path.suffix.lower() == ".toml":
        if not path.is_file():
            raise PolicyError(f"no such policy file: {name_or_path}")
        return load_policy_file(path)
    known = ", ".join(sorted(BUILTIN))
    raise PolicyError(f"unknown policy {name_or_path!r}. Built-in policies: {known}.")


def describe_builtins() -> list[dict[str, str]]:
    return [
        {"name": policy.name, "default": policy.default, "description": policy.description}
        for policy in BUILTIN.values()
    ]
