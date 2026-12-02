"""Policy engine, presets, and TOML loader tests."""

from __future__ import annotations

import pytest

from harness.policy import PolicyError, describe_builtins, policy_from_dict, resolve_policy
from harness.policy.engine import evaluate
from harness.policy.presets import ASK_ALL, AUTO, BUILTIN, GUARDED, PLAN, READ_ONLY
from harness.policy.types import Policy, Rule


def test_auto_allows_everything() -> None:
    assert evaluate(AUTO, tool="write_file", risk="write", args={}).decision == "allow"
    assert evaluate(AUTO, tool="run_shell", risk="execute", args={}).decision == "allow"


def test_read_only_allows_reads_and_denies_mutations() -> None:
    assert evaluate(READ_ONLY, tool="read_file", risk="read", args={}).decision == "allow"
    for tool, risk in (("write_file", "write"), ("run_shell", "execute")):
        decision = evaluate(READ_ONLY, tool=tool, risk=risk, args={})
        assert decision.decision == "deny"
        assert "read-only" in decision.reason


def test_plan_is_read_only_plus_a_prompt_suffix() -> None:
    assert evaluate(PLAN, tool="write_file", risk="write", args={}).decision == "deny"
    assert PLAN.system_suffix.strip()
    assert "plan" in PLAN.system_suffix.lower()


def test_guarded_reads_allow_writes_ask_execute_denies() -> None:
    assert evaluate(GUARDED, tool="read_file", risk="read", args={}).decision == "allow"
    assert evaluate(GUARDED, tool="write_file", risk="write", args={}).decision == "ask"
    assert evaluate(GUARDED, tool="run_shell", risk="execute", args={}).decision == "deny"


def test_ask_all_asks_even_for_reads() -> None:
    assert evaluate(ASK_ALL, tool="calculator", risk="read", args={}).decision == "ask"


def test_first_matching_rule_wins() -> None:
    policy = Policy(
        name="test",
        default="allow",
        rules=(
            Rule(tool="write_file", decision="deny", reason="no writes"),
            Rule(tool="*", decision="allow"),
        ),
    )
    decision = evaluate(policy, tool="write_file", risk="write", args={})
    assert (decision.decision, decision.reason, decision.rule) == ("deny", "no writes", 0)


def test_risk_filter_only_matches_that_risk() -> None:
    policy = Policy(
        name="test",
        default="allow",
        rules=(Rule(tool="*", decision="deny", risk=("execute",), reason="no shell"),),
    )
    assert evaluate(policy, tool="run_shell", risk="execute", args={}).decision == "deny"
    assert evaluate(policy, tool="write_file", risk="write", args={}).decision == "allow"


def test_args_glob_rule() -> None:
    policy = Policy(
        name="docs",
        default="deny",
        rules=(
            Rule(
                tool="write_file",
                decision="ask",
                args={"path": "docs/*.md"},
                reason="docs need review",
            ),
        ),
    )
    ask = evaluate(policy, tool="write_file", risk="write", args={"path": "docs/x.md"})
    deny = evaluate(policy, tool="write_file", risk="write", args={"path": "src/x.py"})
    assert ask.decision == "ask"
    assert deny.decision == "deny"


def test_missing_or_non_string_arg_does_not_match() -> None:
    policy = Policy(
        name="test",
        default="allow",
        rules=(Rule(tool="write_file", decision="deny", args={"path": "*.md"}),),
    )
    assert evaluate(policy, tool="write_file", risk="write", args={}).decision == "allow"
    assert evaluate(policy, tool="write_file", risk="write", args={"path": 3}).decision == "allow"


def test_default_reason_names_the_policy() -> None:
    decision = evaluate(READ_ONLY, tool="anything", risk="write", args={})
    assert "read-only" in decision.reason


def test_policy_from_dict_roundtrip() -> None:
    policy = policy_from_dict(
        {
            "name": "docs",
            "default": "deny",
            "description": "docs only",
            "system_suffix": "be careful",
            "rules": [
                {"tool": "read_*", "decision": "allow"},
                {
                    "tool": "write_file",
                    "decision": "ask",
                    "risk": ["write"],
                    "args": {"path": "*.md"},
                    "reason": "review",
                },
            ],
        }
    )
    assert policy.name == "docs"
    assert policy.default == "deny"
    assert policy.system_suffix == "be careful"
    assert [rule.tool for rule in policy.rules] == ["read_*", "write_file"]
    assert policy.rules[1].risk == ("write",)


def test_policy_from_dict_rejects_unknown_keys() -> None:
    with pytest.raises(PolicyError, match="invalid policy"):
        policy_from_dict({"name": "x", "default": "allow", "extra": 1})


def test_policy_from_dict_rejects_bad_decision() -> None:
    with pytest.raises(PolicyError, match="invalid policy"):
        policy_from_dict({"name": "x", "rules": [{"tool": "*", "decision": "maybe"}]})


def test_resolve_builtin_and_unknown() -> None:
    assert resolve_policy("auto") is AUTO
    with pytest.raises(PolicyError, match="unknown policy"):
        resolve_policy("nope")


def test_load_policy_file(tmp_path) -> None:
    path = tmp_path / "docs.toml"
    path.write_text(
        'name = "docs-only"\ndefault = "deny"\n\n[[rules]]\ntool = "read_*"\ndecision = "allow"\n',
        encoding="utf-8",
    )
    policy = resolve_policy(str(path))
    assert policy.name == "docs-only"
    assert evaluate(policy, tool="read_file", risk="read", args={}).decision == "allow"


def test_load_policy_file_errors(tmp_path) -> None:
    with pytest.raises(PolicyError, match="no such policy file"):
        resolve_policy(str(tmp_path / "missing.toml"))
    bad = tmp_path / "bad.toml"
    bad.write_text("name = [", encoding="utf-8")
    with pytest.raises(PolicyError, match="invalid TOML"):
        resolve_policy(str(bad))


def test_describe_builtins_lists_all_presets() -> None:
    items = describe_builtins()
    assert {item["name"] for item in items} == set(BUILTIN)
    assert all(item["default"] in {"allow", "deny", "ask"} for item in items)
