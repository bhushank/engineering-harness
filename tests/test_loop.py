"""Loop tests: every stop reason, error-as-observation, and the event stream."""

from __future__ import annotations

import asyncio
import json

from harness.config import Config
from harness.loop.agent_loop import AgentLoop
from harness.loop.types import AssistantTurn, ModelError, ToolCall
from harness.model.scripted import ScriptedModel
from harness.tools import default_registry


def call(name: str = "calculator", call_id: str = "call_1", **args: object) -> ToolCall:
    return ToolCall(id=call_id, name=name, raw_args=json.dumps(args), args=args)


def assistant(
    content: str | None = None, calls: tuple[ToolCall, ...] = (), **kwargs: object
) -> AssistantTurn:
    return AssistantTurn(content=content, tool_calls=calls, **kwargs)  # type: ignore[arg-type]


def make(turns: list[AssistantTurn], **cfg_overrides: object) -> AgentLoop:
    cfg = Config(model="scripted", api_key="test", **cfg_overrides)  # type: ignore[arg-type]
    return AgentLoop(model=ScriptedModel(turns), tools=default_registry(), config=cfg)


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
        "run_started",
        "model_requested",
        "assistant_turn",
        "tool_started",
        "tool_finished",
        "model_requested",
        "assistant_turn",
        "run_finished",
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
    tool_finished = [e for e in result.events if e.type == "tool_finished"][0]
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
