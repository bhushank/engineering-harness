"""CLI exit codes and the --max-steps override (no network: fake client)."""

from __future__ import annotations

import json
from pathlib import Path

from harness.cli import main
from harness.loop.transcript import read_transcript, render_replay
from harness.loop.types import AssistantTurn, ToolCall
from harness.model.scripted import ScriptedModel


def _call(expression: str, call_id: str) -> ToolCall:
    args = {"expression": expression}
    return ToolCall(call_id, "calculator", json.dumps(args), args)


class _FakeClient:
    """Stands in for OpenAIClient so the CLI can run fully offline."""

    turns: list[AssistantTurn] = []

    def __init__(self) -> None:
        self.model = ScriptedModel(self.turns)

    @classmethod
    def from_config(cls, cfg: object) -> _FakeClient:
        return cls()

    async def complete(self, **kwargs: object) -> AssistantTurn:
        return await self.model.complete(**kwargs)  # type: ignore[arg-type]

    async def aclose(self) -> None:
        return None


def _wired(monkeypatch, turns: list[AssistantTurn]) -> None:
    monkeypatch.setenv("AGENT_API_KEY", "test")
    monkeypatch.setattr("harness.cli.OpenAIClient", type("Fake", (_FakeClient,), {"turns": turns}))


def test_guardrail_stop_exits_2(monkeypatch, tmp_path: Path) -> None:
    turns = [
        AssistantTurn(
            content="",
            tool_calls=(_call(f"{i} + 1", f"c{i}"),),
            stop_reason="tool_calls",
        )
        for i in range(5)
    ]
    _wired(monkeypatch, turns)
    path = tmp_path / "run.jsonl"

    code = main(["--max-steps", "2", "loop forever", "--transcript", str(path)])

    assert code == 2
    tf = read_transcript(path)
    assert tf.result is not None
    assert tf.result["reason"] == "max_steps"


def test_model_error_exits_1(monkeypatch) -> None:
    _wired(monkeypatch, [])
    assert main(["nothing to say"]) == 1


def test_list_policies(capsys) -> None:
    assert main(["--list-policies"]) == 0
    out = capsys.readouterr().out
    for name in ("auto", "read-only", "plan", "guarded", "ask-all"):
        assert name in out


def test_unknown_policy_exits_2(capsys) -> None:
    assert main(["--policy", "nope", "hi"]) == 2
    assert "unknown policy" in capsys.readouterr().err


def test_policy_flag_lands_in_transcript(monkeypatch, tmp_path: Path) -> None:
    write = ToolCall(
        "w1", "write_file", '{"path": "x.txt", "content": "hi"}', {"path": "x.txt", "content": "hi"}
    )
    turns = [
        AssistantTurn(content="", tool_calls=(write,), stop_reason="tool_calls"),
        AssistantTurn(content="denied, moving on"),
    ]
    _wired(monkeypatch, turns)
    path = tmp_path / "run.jsonl"

    code = main(["--policy", "read-only", "write a file", "--transcript", str(path)])

    assert code == 0
    tf = read_transcript(path)
    assert tf.meta["policy"] == "read-only"
    assert tf.result is not None and tf.result["reason"] == "final_answer"
    tool_messages = [m for m in tf.messages if m.role == "tool"]
    assert tool_messages and "denied write_file" in (tool_messages[0].content or "")
    assert "policy: deny write_file" in render_replay(tf)
