"""Loop tests: every stop reason, error-as-observation, and the event stream."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import BaseModel

from harness.config import Config
from harness.loop.agent_loop import AgentLoop
from harness.loop.transcript import Recorder, read_transcript
from harness.loop.types import AssistantTurn, ModelError, ToolCall, ToolResult
from harness.model.scripted import ScriptedModel
from harness.policy.presets import GUARDED, PLAN, READ_ONLY
from harness.policy.types import ApprovalOutcome, ApprovalRequest, Policy
from harness.tools import default_registry
from harness.tools.registry import ToolRegistry


def call(name: str = "calculator", call_id: str = "call_1", **args: object) -> ToolCall:
    return ToolCall(id=call_id, name=name, raw_args=json.dumps(args), args=args)


def assistant(
    content: str | None = None, calls: tuple[ToolCall, ...] = (), **kwargs: object
) -> AssistantTurn:
    return AssistantTurn(content=content, tool_calls=calls, **kwargs)  # type: ignore[arg-type]


def make(
    turns: list[AssistantTurn],
    *,
    policy: Policy | None = None,
    approver: object | None = None,
    **cfg_overrides: object,
) -> AgentLoop:
    cfg = Config(model="scripted", api_key="test", **cfg_overrides)  # type: ignore[arg-type]
    return AgentLoop(
        model=ScriptedModel(turns),
        tools=default_registry(),
        config=cfg,
        policy=policy,
        approver=approver,  # type: ignore[arg-type]
    )


class FakeApprover:
    def __init__(self, approved: bool = True, by: str = "human", delay: float = 0.0) -> None:
        self.approved = approved
        self.by = by
        self.delay = delay
        self.requests: list[ApprovalRequest] = []

    async def request(self, request: ApprovalRequest) -> ApprovalOutcome:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        return ApprovalOutcome(approved=self.approved, by=self.by)


async def test_direct_answer() -> None:
    loop = make([assistant("Hello there.")])
    result = await loop.run("say hi")
    assert result.reason == "final_answer"
    assert result.answer == "Hello there."
    assert result.steps == 1
    assert [m.role for m in result.transcript] == ["user", "assistant"]


async def test_tool_call_roundtrip() -> None:
    loop = make(
        [
            assistant(
                "Let me compute that.",
                (call(expression="2 + 2"),),
                input_tokens=10,
                output_tokens=5,
                stop_reason="tool_calls",
            ),
            assistant("The answer is 4.", input_tokens=20, output_tokens=4),
        ]
    )
    result = await loop.run("what is 2 + 2?")

    assert result.reason == "final_answer"
    assert result.answer == "The answer is 4."
    roles = [m.role for m in result.transcript]
    assert roles == ["user", "assistant", "tool", "assistant"]
    observation = result.transcript[2]
    assert observation.tool_call_id == "call_1"
    assert observation.content == "4"
    assert observation.is_error is False
    assert result.input_tokens == 30
    assert result.output_tokens == 9

    event_types = [e.type for e in result.events]
    assert event_types == [
        "turn/start",
        "user/message",
        "step/start",
        "agent/request",
        "request/context",
        "assistant/message",
        "tool/call",
        "tool/result",
        "step/end",
        "step/start",
        "agent/request",
        "request/context",
        "assistant/message",
        "step/end",
        "turn/end",
    ]
    assert result.events[-1].data["reason"] == "final_answer"


async def test_model_actually_sees_the_observation() -> None:
    model = ScriptedModel(
        [
            assistant(calls=(call(expression="6 * 7"),), stop_reason="tool_calls"),
            assistant("42"),
        ]
    )
    loop = AgentLoop(
        model=model, tools=default_registry(), config=Config(model="scripted", api_key="k")
    )
    await loop.run("6*7?")
    second_request = model.requests[1]["messages"]
    assert second_request[-1].role == "tool"
    assert second_request[-1].content == "42"
    assert model.requests[0]["tools"]


async def test_tool_error_becomes_observation() -> None:
    loop = make(
        [
            assistant(calls=(call(expression="1 / 0"),), stop_reason="tool_calls"),
            assistant("Division by zero."),
        ]
    )
    result = await loop.run("divide")
    observation = result.transcript[2]
    assert observation.is_error is True
    assert "division by zero" in (observation.content or "")
    assert result.reason == "final_answer"
    tool_finished = [e for e in result.events if e.type == "tool/result"][0]
    assert tool_finished.data["is_error"] is True


async def test_unknown_tool_is_an_observation() -> None:
    loop = make(
        [
            assistant(calls=(call(name="teleport", call_id="c9"),), stop_reason="tool_calls"),
            assistant("No such tool."),
        ]
    )
    result = await loop.run("teleport")
    observation = result.transcript[2]
    assert observation.is_error is True
    assert "Unknown tool 'teleport'" in (observation.content or "")
    assert result.reason == "final_answer"


async def test_invalid_tool_arguments_are_an_observation() -> None:
    bad = ToolCall(id="c1", name="calculator", raw_args="{not json", args={})
    loop = make([assistant(calls=(bad,), stop_reason="tool_calls"), assistant("Bad args.")])
    result = await loop.run("x")
    observation = result.transcript[2]
    assert observation.is_error is True
    assert "Invalid arguments for calculator" in (observation.content or "")


async def test_loop_detected_on_identical_calls() -> None:
    turn = assistant("again", (call(expression="1 + 1"),), stop_reason="tool_calls")
    loop = make([turn, turn])
    result = await loop.run("loop forever")
    assert result.reason == "loop_detected"
    assert result.steps == 2
    assert [m.role for m in result.transcript] == ["user", "assistant", "tool", "assistant"]


async def test_max_steps_stop() -> None:
    a = assistant("a", (call(expression="1 + 1"),), stop_reason="tool_calls")
    b = assistant("b", (call(expression="2 + 2"),), stop_reason="tool_calls")
    c = assistant("c", (call(expression="3 + 3"),), stop_reason="tool_calls")
    loop = make([a, b, c], max_steps=2)
    result = await loop.run("keep going")
    assert result.reason == "max_steps"
    assert result.steps == 2
    assert result.answer is None
    assert "step limit" in (result.error or "")


async def test_token_budget_stop() -> None:
    loop = make(
        [
            assistant(
                "working",
                (call(expression="1 + 1"),),
                input_tokens=2000,
                output_tokens=1,
                stop_reason="tool_calls",
            )
        ],
        max_tokens=1000,
    )
    result = await loop.run("spend")
    assert result.reason == "budget_exhausted"
    assert result.error == "token budget exhausted"
    assert result.steps == 1


async def test_model_error_stop() -> None:
    loop = make([])
    result = await loop.run("nothing scripted")
    assert result.reason == "model_error"
    assert result.error == "scripted model exhausted"


async def test_empty_assistant_turn_is_an_error() -> None:
    loop = make([assistant(None)])
    result = await loop.run("say nothing")
    assert result.reason == "model_error"
    assert "neither text nor tool calls" in (result.error or "")


async def test_cancellation_returns_a_result() -> None:
    class BlockingModel:
        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def complete(self, **kwargs: object) -> AssistantTurn:
            self.started.set()
            await asyncio.Event().wait()
            raise ModelError("unreachable")

    model = BlockingModel()
    loop = AgentLoop(model=model, tools=default_registry(), config=Config(model="x", api_key="k"))
    task = asyncio.create_task(loop.run("hang"))
    await asyncio.wait_for(model.started.wait(), timeout=2)
    task.cancel()
    result = await task
    assert result.reason == "cancelled"
    assert result.error == "cancelled"


async def test_time_budget_stop() -> None:
    class SlowModel:
        async def complete(self, **kwargs: object) -> AssistantTurn:
            await asyncio.sleep(0.05)
            return AssistantTurn(
                content="slow",
                tool_calls=(call(expression="1 + 1"),),
                stop_reason="tool_calls",
            )

    loop = AgentLoop(
        model=SlowModel(),
        tools=default_registry(),
        config=Config(model="x", api_key="k", max_seconds=0.01),
    )
    result = await loop.run("be slow")
    assert result.reason == "budget_exhausted"
    assert result.error == "time budget exhausted"


async def test_on_message_matches_transcript() -> None:
    seen = []
    loop = make(
        [
            assistant(calls=(call(expression="1 + 1"),), stop_reason="tool_calls"),
            assistant("2"),
        ]
    )
    result = await loop.run("1+1", on_message=seen.append)
    assert seen == list(result.transcript)


async def test_system_prompt_is_passed() -> None:
    model = ScriptedModel([assistant("ok")])
    cfg = Config(model="scripted", api_key="k", system="be terse")
    loop = AgentLoop(model=model, tools=default_registry(), config=cfg)
    await loop.run("hi")
    assert model.requests[0]["system"] == "be terse"


async def test_two_calls_in_one_turn() -> None:
    loop = make(
        [
            assistant(
                calls=(
                    call(expression="2 + 2", call_id="a"),
                    call(expression="3 + 3", call_id="b"),
                ),
                stop_reason="tool_calls",
            ),
            assistant("done"),
        ]
    )
    result = await loop.run("two calls")
    tools = [m for m in result.transcript if m.role == "tool"]
    assert [t.tool_call_id for t in tools] == ["a", "b"]
    assert [t.content for t in tools] == ["4", "6"]
    started = [e.data["call_id"] for e in result.events if e.type == "tool/call"]
    assert started == ["a", "b"]


async def test_two_tools_end_to_end(tmp_path: Path) -> None:
    (tmp_path / "numbers.txt").write_text("41", encoding="utf-8")
    loop = make(
        [
            assistant(
                calls=(call(name="read_file", call_id="r1", path="numbers.txt"),),
                stop_reason="tool_calls",
            ),
            assistant(calls=(call(expression="41 + 1", call_id="c1"),), stop_reason="tool_calls"),
            assistant("42"),
        ],
        workspace=tmp_path,
    )
    result = await loop.run("read a file, then add one")

    assert result.reason == "final_answer"
    assert result.answer == "42"
    tools = [m for m in result.transcript if m.role == "tool"]
    assert [t.content for t in tools] == ["41", "42"]


async def test_cancel_mid_tool_leaves_parseable_transcript(tmp_path: Path) -> None:
    class NoArgs(BaseModel):
        pass

    class SlowTool:
        name = "slow"
        description = "Sleeps long enough to cancel mid-tool."
        args_model = NoArgs

        async def run(self, args: object, ctx: object) -> ToolResult:
            await asyncio.sleep(10)
            return ToolResult("done")

    registry = ToolRegistry()
    registry.add(SlowTool())
    path = tmp_path / "run.jsonl"
    recorder = Recorder(path, run_id="r1", task="t", model="scripted", system="s")
    loop = AgentLoop(
        model=ScriptedModel(
            [assistant(calls=(call(name="slow", call_id="c1"),), stop_reason="tool_calls")]
        ),
        tools=registry,
        config=Config(model="scripted", api_key="k"),
        event_sinks=(recorder.on_event,),
    )
    task = asyncio.create_task(loop.run("t", run_id="r1", on_message=recorder.on_message))
    await asyncio.sleep(0.1)
    task.cancel()
    result = await task
    recorder.finish(result)

    tf = read_transcript(path)
    assert tf.result is not None
    assert tf.result["reason"] == "cancelled"
    assert any(event["event"] == "tool/call" for event in tf.events)


def write_call(call_id: str = "call_w", path: str = "out.txt", content: str = "hello") -> ToolCall:
    return call(name="write_file", call_id=call_id, path=path, content=content)


async def test_policy_deny_becomes_an_observation(tmp_path: Path) -> None:
    loop = make(
        [assistant(calls=(write_call(),), stop_reason="tool_calls"), assistant("understood")],
        policy=READ_ONLY,
        workspace=tmp_path,
    )
    result = await loop.run("write a file")

    assert result.reason == "final_answer"
    assert result.policy == "read-only"
    observation = result.transcript[2]
    assert observation.role == "tool" and observation.is_error
    assert "denied write_file" in (observation.content or "")
    assert not (tmp_path / "out.txt").exists()
    types = [e.type for e in result.events]
    assert "hook/decision" in types
    finished = [e for e in result.events if e.type == "tool/result"]
    assert finished and finished[0].data["denied"] is True


async def test_ask_without_approver_is_denied(tmp_path: Path) -> None:
    loop = make(
        [assistant(calls=(write_call(),), stop_reason="tool_calls"), assistant("ok")],
        policy=GUARDED,
        workspace=tmp_path,
    )
    result = await loop.run("write")
    assert "approval unavailable" in (result.transcript[2].content or "")
    types = [e.type for e in result.events]
    assert "approval/unavailable" in types
    assert "approval/requested" not in types
    assert not (tmp_path / "out.txt").exists()


async def test_ask_approved_runs_the_tool(tmp_path: Path) -> None:
    approver = FakeApprover()
    loop = make(
        [assistant(calls=(write_call(),), stop_reason="tool_calls"), assistant("ok")],
        policy=GUARDED,
        approver=approver,
        workspace=tmp_path,
    )
    result = await loop.run("write")

    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "hello"
    assert result.transcript[2].content == "wrote 5 bytes to out.txt"
    assert approver.requests and approver.requests[0].tool == "write_file"
    resolved = [e for e in result.events if e.type == "approval/resolved"]
    assert resolved and resolved[0].data["approved"] is True


async def test_ask_denied_by_approver(tmp_path: Path) -> None:
    loop = make(
        [assistant(calls=(write_call(),), stop_reason="tool_calls"), assistant("ok")],
        policy=GUARDED,
        approver=FakeApprover(approved=False, by="human"),
        workspace=tmp_path,
    )
    result = await loop.run("write")
    assert "approval denied by human" in (result.transcript[2].content or "")
    assert not (tmp_path / "out.txt").exists()


async def test_ask_timeout_is_a_denial(tmp_path: Path) -> None:
    loop = make(
        [assistant(calls=(write_call(),), stop_reason="tool_calls"), assistant("ok")],
        policy=GUARDED,
        approver=FakeApprover(delay=0.3),
        approval_timeout_s=0.01,
        workspace=tmp_path,
    )
    result = await loop.run("write")
    assert "timed out" in (result.transcript[2].content or "")
    assert not (tmp_path / "out.txt").exists()


async def test_plan_policy_appends_a_system_suffix() -> None:
    cfg = Config(model="scripted", api_key="test")
    model = ScriptedModel([assistant("done")])
    loop = AgentLoop(model=model, tools=default_registry(), config=cfg, policy=PLAN)
    result = await loop.run("plan it")

    assert result.policy == "plan"
    assert PLAN.system_suffix.strip() in result.system
    assert model.requests[0]["system"] == result.system


async def test_auto_policy_stays_silent() -> None:
    loop = make(
        [
            assistant(calls=(call(expression="1 + 1"),), stop_reason="tool_calls"),
            assistant("2"),
        ]
    )
    result = await loop.run("math")
    assert result.policy == "auto"
    assert "hook/decision" not in [e.type for e in result.events]
    assert "approval/requested" not in [e.type for e in result.events]


async def test_cancel_while_approval_pending(tmp_path: Path) -> None:
    loop = make(
        [assistant(calls=(write_call(),), stop_reason="tool_calls")],
        policy=GUARDED,
        approver=FakeApprover(delay=5.0),
        workspace=tmp_path,
    )
    task = asyncio.create_task(loop.run("write"))
    await asyncio.sleep(0.05)
    task.cancel()
    result = await task

    assert result.reason == "cancelled"
    assert not (tmp_path / "out.txt").exists()
