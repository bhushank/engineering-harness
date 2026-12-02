"""Built-in execution modes.

``auto`` is the default so step-1 behaviour is unchanged until a policy is asked for.
"""

from __future__ import annotations

from harness.policy.types import Policy, Rule

PLAN_SUFFIX = (
    "You are in plan mode. Use read-only tools to research the workspace, then propose "
    "a concrete, ordered plan for the user to approve. You cannot run write or execute "
    "tools in this mode; describe the changes instead of performing them."
)

AUTO = Policy(
    name="auto",
    default="allow",
    description="No restrictions beyond budgets and loop detection (step-1 behaviour).",
)

READ_ONLY = Policy(
    name="read-only",
    default="deny",
    description="Only read-only tools may run; every mutation is refused.",
    rules=(Rule(tool="*", risk=("read",), decision="allow", reason="read-only tool"),),
)

PLAN = Policy(
    name="plan",
    default="deny",
    description="Read-only research plus a prompt that asks for a plan, not edits.",
    rules=(Rule(tool="*", risk=("read",), decision="allow", reason="read-only tool"),),
    system_suffix=PLAN_SUFFIX,
)

GUARDED = Policy(
    name="guarded",
    default="deny",
    description="Reads run; writes ask a human; execute tools are refused.",
    rules=(
        Rule(tool="*", risk=("read",), decision="allow", reason="read-only tool"),
        Rule(
            tool="*",
            risk=("write",),
            decision="ask",
            reason="state-changing tools need approval",
        ),
        Rule(tool="*", risk=("execute",), decision="deny", reason="execute tools are disabled"),
    ),
)

ASK_ALL = Policy(
    name="ask-all",
    default="ask",
    description="Every tool call needs human approval (exercises the approval path).",
)

BUILTIN: dict[str, Policy] = {
    policy.name: policy for policy in (AUTO, READ_ONLY, PLAN, GUARDED, ASK_ALL)
}
