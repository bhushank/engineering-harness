"""Policy evaluation: one pure function, used by both the CLI and the web app."""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import Any

from harness.policy.types import Policy, PolicyDecision, ToolRisk


def evaluate(
    policy: Policy,
    *,
    tool: str,
    risk: ToolRisk,
    args: dict[str, Any],
) -> PolicyDecision:
    """Return allow/deny/ask for one validated tool call. Pure and synchronous."""
    for index, rule in enumerate(policy.rules):
        if not fnmatchcase(tool, rule.tool):
            continue
        if rule.risk and risk not in rule.risk:
            continue
        if not _args_match(rule.args, args):
            continue
        return PolicyDecision(rule.decision, rule.reason or "matched rule", rule=index)
    return PolicyDecision(policy.default, f"default of policy {policy.name!r}")


def _args_match(matchers: dict[str, str], args: dict[str, Any]) -> bool:
    for name, pattern in matchers.items():
        value = args.get(name)
        if not isinstance(value, str) or not fnmatchcase(value, pattern):
            return False
    return True
