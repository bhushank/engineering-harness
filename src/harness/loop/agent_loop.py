"""The ReAct loop: the whole harness in ~130 lines.

Invariant: the transcript is an append-only list of messages. The loop never
edits earlier entries, so what the harness replays is what the model saw.
Every non-final stop is an explicit StopReason, never an exception in normal
operation. Tool failures become observations (`is_error=True`) instead of
crashing the run.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from harness.config import Config
from harness.events import Emitter, Event, EventSink
from harness.loop.types import (
    AssistantTurn,
    Message,
    ModelClient,
    ModelError,
    StopReason,
    ToolCall,
    ToolContext,
)
from harness.tools.registry import ToolRegistry


@dataclass(frozen=True, slots=True)
class LoopResult:
    run_id: str
    task: str
    model: str
    system: str
    answer: str | None
    reason: StopReason
    steps: int
    transcript: tuple[Message, ...]
    events: tuple[Event, ...]
    input_tokens: int
    output_tokens: int
    elapsed_ms: int
    error: str | None = None


MessageWriter = Callable[[Message], None]


class AgentLoop:
    def __init__(
        self,
        *,
        model: ModelClient,
        tools: ToolRegistry,
        config: Config,
        event_sinks: tuple[EventSink, ...] = (),
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config
        self._sinks = list(event_sinks)

    async def run(
        self,
        task: str,
        *,
        run_id: str | None = None,
        on_message: MessageWriter | None = None,
    ) -> LoopResult:
        started = time.monotonic()
        run_id = run_id or uuid.uuid4().hex[:12]
        transcript: list[Message] = []
        records: list[Event] = []
        emitter = Emitter()
        emitter.subscribe(records.append)
        for sink in self._sinks:
            emitter.subscribe(sink)

        ctx = ToolContext(cwd=self.config.workspace, run_id=run_id)
        input_tokens = 0
        output_tokens = 0
        steps_done = 0
        seen: set[tuple[tuple[str, str], ...]] = set()

        def append(message: Message) -> None:
            transcript.append(message)
            if on_message is not None:
                on_message(message)

        def finish(
            reason: StopReason, *, answer: str | None = None, error: str | None = None
        ) -> LoopResult:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            emitter.emit(
                "run_finished",
                reason=reason,
                answer=answer,
                steps=steps_done,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=elapsed_ms,
                error=error,
            )
            return LoopResult(
                run_id=run_id,
                task=task,
                model=self.config.model,
                system=self.config.system,
                answer=answer,
                reason=reason,
                steps=steps_done,
                transcript=tuple(transcript),
                events=tuple(records),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=elapsed_ms,
                error=error,
            )

        emitter.emit(
            "run_started",
            run_id=run_id,
            task=task,
            model=self.config.model,
            system=self.config.system,
        )
        append(Message(role="user", content=task))

        try:
            for step in range(1, self.config.max_steps + 1):
                if time.monotonic() - started > self.config.max_seconds:
                    return finish("budget_exhausted", error="time budget exhausted")
                if input_tokens + output_tokens >= self.config.max_tokens:
                    return finish("budget_exhausted", error="token budget exhausted")

                emitter.emit("model_requested", step=step, message_count=len(transcript))
                try:
                    turn: AssistantTurn = await self.model.complete(
                        system=self.config.system,
                        messages=transcript,
                        tools=self.tools.specs(),
                    )
                except ModelError as exc:
                    return finish("model_error", error=str(exc))

                steps_done = step
                input_tokens += turn.input_tokens
                output_tokens += turn.output_tokens
                emitter.emit(
                    "assistant_turn",
                    step=step,
                    content=turn.content,
                    tool_calls=[
                        {"id": c.id, "name": c.name, "args": c.args or _safe_args(c.raw_args)}
                        for c in turn.tool_calls
                    ],
                    stop_reason=turn.stop_reason,
                    input_tokens=turn.input_tokens,
                    output_tokens=turn.output_tokens,
                )
                append(
                    Message(
                        role="assistant",
                        content=turn.content,
                        tool_calls=turn.tool_calls,
                    )
                )

                if turn.stop_reason == "max_tokens":
                    return finish(
                        "budget_exhausted",
                        answer=turn.content,
                        error="model stopped at max_tokens",
                    )
                if not turn.tool_calls:
                    text = (turn.content or "").strip()
                    if not text:
                        return finish(
                            "model_error", error="model returned neither text nor tool calls"
                        )
                    return finish("final_answer", answer=text)

                key = tuple((c.name, c.raw_args) for c in turn.tool_calls)
                if key in seen:
                    return finish("loop_detected", answer=turn.content)
                seen.add(key)

                for call in turn.tool_calls:
                    await self._execute_tool(emitter, ctx, call, step, append)

            return finish("max_steps", error=f"step limit reached ({self.config.max_steps})")
        except asyncio.CancelledError:
            return finish("cancelled", error="cancelled")
        except Exception as exc:
            return finish("model_error", error=f"{type(exc).__name__}: {exc}")

    async def _execute_tool(
        self,
        emitter: Emitter,
        ctx: ToolContext,
        call: ToolCall,
        step: int,
        append: MessageWriter,
    ) -> None:
        args = call.args or _safe_args(call.raw_args)
        emitter.emit("tool_started", step=step, call_id=call.id, name=call.name, args=args)
        started = time.monotonic()
        result = await self.tools.execute(call, ctx, self.config.tool_output_chars)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        emitter.emit(
            "tool_finished",
            step=step,
            call_id=call.id,
            name=call.name,
            is_error=result.is_error,
            preview=result.content[:300],
            elapsed_ms=elapsed_ms,
        )
        append(
            Message(
                role="tool",
                content=result.content,
                tool_call_id=call.id,
                is_error=result.is_error,
            )
        )


def _safe_args(raw: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}
