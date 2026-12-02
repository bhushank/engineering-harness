"""Execution-policy contracts: named modes that decide what a tool call may do.

A policy is data. It is evaluated in code, before a tool runs, so the model cannot
argue its way past a rule — it only ever sees the decision as a tool observation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Decision = Literal["allow", "deny", "ask"]
ToolRisk = Literal["read", "write", "execute"]


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    decision: Decision
    reason: str
    rule: int | None = None  # index into Policy.rules; None means the policy default


@dataclass(frozen=True, slots=True)
class Rule:
    """First matching rule wins. Empty matchers mean "any".

    ``tool`` is a glob over tool names, ``risk`` an allow-list of risk classes and
    ``args`` maps argument names to globs over their validated string values.
    """

    tool: str = "*"
    decision: Decision = "allow"
    risk: tuple[ToolRisk, ...] = ()
    args: dict[str, str] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    default: Decision = "allow"
    rules: tuple[Rule, ...] = ()
    system_suffix: str = ""
    description: str = ""


class PolicyError(ValueError):
    """Raised when a policy name or TOML file cannot be resolved."""


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    run_id: str
    call_id: str
    approval_id: str
    tool: str
    args: dict[str, Any]
    reason: str
    timeout_s: float


@dataclass(frozen=True, slots=True)
class ApprovalOutcome:
    approved: bool
    by: str = "auto"  # "human", "auto", "timeout", "no approver", ...


class Approver(Protocol):
    async def request(self, request: ApprovalRequest) -> ApprovalOutcome: ...
