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
from dataclasses import dataclass, replace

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
from harness.pipeline.builtin import policy_hook, truncate_hook
from harness.pipeline.hooks import HookSet, run_waterfall
from harness.pipeline.phases import (
    PipelineContext,
    PostExecuteCall,
    PostExecuteResult,
    PreExecuteCall,
    PreExecuteResult,
    PreStepCall,
    PreStepResult,
    allow,
    deny,
)
from harness.policy.presets import AUTO
from harness.policy.types import (
    ApprovalOutcome,
    ApprovalRequest,
    Approver,
    Policy,
)
from harness.tools.registry import ToolRegistry
from harness.verify.criteria import DEFAULT_CRITERION
from harness.verify.types import Criterion, Evaluation, EvaluationError, Evaluator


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
    policy: str = "auto"
    verification: Evaluation | None = None
    verifications: int = 0


MessageWriter = Callable[[Message], None]


class AgentLoop:
    def __init__(
        self,
        *,
        model: ModelClient,
        tools: ToolRegistry,
        config: Config,
        event_sinks: tuple[EventSink, ...] = (),
        policy: Policy | None = None,
        approver: Approver | None = None,
        evaluator: Evaluator | None = None,
        criteria: tuple[Criterion, ...] = (),
        max_verifications: int | None = None,
        hooks: HookSet | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config
        self.policy = policy or AUTO
        self.approver = approver
        self.hooks = hooks or HookSet()
        self._pre_step_hooks = [*self.hooks.pre_step]
        self._pre_execute_hooks = [*self.hooks.pre_execute, policy_hook]
        self._post_execute_hooks = [*self.hooks.post_execute, truncate_hook]
        self.evaluator = evaluator
        self.criteria = criteria
        self.max_verifications = (
            config.max_verifications if max_verifications is None else max_verifications
        )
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
        system = self._system_prompt()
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
        verification: Evaluation | None = None
        verifications = 0
        criteria = self.criteria or (DEFAULT_CRITERION,)
        step = 0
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
                "turn/end",
                reason=reason,
                answer=answer,
                steps=steps_done,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=elapsed_ms,
                error=error,
                verified=verification is not None,
                verdict=verification.verdict if verification is not None else None,
            )
            return LoopResult(
                run_id=run_id,
                task=task,
                model=self.config.model,
                system=system,
                answer=answer,
                reason=reason,
                steps=steps_done,
                transcript=tuple(transcript),
                events=tuple(records),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_ms=elapsed_ms,
                error=error,
                policy=self.policy.name,
                verification=verification,
                verifications=verifications,
            )

        emitter.emit(
            "turn/start",
            run_id=run_id,
            task=task,
            model=self.config.model,
            system=system,
            policy=self.policy.name,
        )
        user_message = Message(role="user", content=task)
        append(user_message)
        emitter.emit("user/message", step=0, message=user_message.to_dict())

        if self._pre_step_hooks:
            pre_ctx = PipelineContext(
                run_id=run_id,
                step=0,
                config=self.config,
                emitter=emitter,
                transcript=transcript,
                tools=self.tools,
                policy=self.policy,
                approver=self.approver,
            )
            pre_call = PreStepCall(
                context=pre_ctx,
                task=task,
                system=system,
                messages=tuple(transcript),
                tool_names=tuple(spec.name for spec in self.tools.specs()),
            )
            try:
                decision = await run_waterfall(self._pre_step_hooks, pre_call, _pre_step_terminal)
            except asyncio.CancelledError:
                return finish("cancelled", error="cancelled")
            except Exception as exc:  # a hook bug must not crash the harness
                return finish("hook_error", error=f"pre-step hook failed: {exc}")
            if decision.rejected is not None:
                return finish("rejected", error=decision.reason or decision.rejected)
            if decision.system is not None:
                system = decision.system
            for extra in decision.extra_messages:
                append(extra)
                if extra.role == "user":
                    emitter.emit("user/message", step=0, message=extra.to_dict())

        try:
            while True:  # one pass per verification round
                while True:  # generate until a candidate answer or a stop
                    if step >= self.config.max_steps:
                        return finish(
                            "max_steps", error=f"step limit reached ({self.config.max_steps})"
                        )
                    if time.monotonic() - started > self.config.max_seconds:
                        return finish("budget_exhausted", error="time budget exhausted")
                    if input_tokens + output_tokens >= self.config.max_tokens:
                        return finish("budget_exhausted", error="token budget exhausted")
                    step += 1

                    emitter.emit("step/start", step=step)
                    emitter.emit(
                        "agent/request",
                        step=step,
                        model=self.config.model,
                        message_count=len(transcript),
                    )
                    emitter.emit(
                        "request/context",
                        step=step,
                        system=system,
                        tool_names=[spec.name for spec in self.tools.specs()],
                        message_count=len(transcript),
                    )
                    try:
                        turn: AssistantTurn = await self.model.complete(
                            system=system,
                            messages=transcript,
                            tools=self.tools.specs(),
                        )
                    except ModelError as exc:
                        return finish("model_error", error=str(exc))

                    steps_done = step
                    input_tokens += turn.input_tokens
                    output_tokens += turn.output_tokens
                    emitter.emit(
                        "assistant/message",
                        step=step,
                        content=turn.content,
                        tool_calls=[
                            {
                                "id": c.id,
                                "name": c.name,
                                "args": c.args or _safe_args(c.raw_args),
                            }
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
                        emitter.emit(
                            "step/end",
                            step=step,
                            input_tokens=turn.input_tokens,
                            output_tokens=turn.output_tokens,
                        )
                        return finish(
                            "budget_exhausted",
                            answer=turn.content,
                            error="model stopped at max_tokens",
                        )
                    if not turn.tool_calls:
                        text = (turn.content or "").strip()
                        if not text:
                            return finish(
                                "model_error",
                                error="model returned neither text nor tool calls",
                            )
                        candidate = text
                        emitter.emit(
                            "step/end",
                            step=step,
                            input_tokens=turn.input_tokens,
                            output_tokens=turn.output_tokens,
                        )
                        break

                    key = tuple((c.name, c.raw_args) for c in turn.tool_calls)
                    if key in seen:
                        emitter.emit(
                            "step/end",
                            step=step,
                            input_tokens=turn.input_tokens,
                            output_tokens=turn.output_tokens,
                        )
                        return finish("loop_detected", answer=turn.content)
                    seen.add(key)

                    for call in turn.tool_calls:
                        await self._execute_tool(emitter, ctx, call, step, append, transcript)
                    emitter.emit(
                        "step/end",
                        step=step,
                        input_tokens=turn.input_tokens,
                        output_tokens=turn.output_tokens,
                    )

                if self.evaluator is None:
                    return finish("final_answer", answer=candidate)

                if verifications >= self.max_verifications:
                    return finish(
                        "verification_failed",
                        answer=candidate,
                        error=f"verification failed after {verifications} round(s)",
                    )

                verifications += 1
                emitter.emit(
                    "verification/started",
                    round=verifications,
                    attempt=step,
                    criteria=[criterion.name for criterion in criteria],
                )
                try:
                    evaluation = await self.evaluator.evaluate(
                        task=task,
                        criteria=criteria,
                        transcript=transcript,
                        final_answer=candidate,
                    )
                except ModelError as exc:
                    return finish("model_error", error=f"evaluator: {exc}")
                except EvaluationError as exc:
                    return finish(
                        "verification_failed",
                        answer=candidate,
                        error=f"evaluator protocol error: {exc}",
                    )

                input_tokens += evaluation.input_tokens
                output_tokens += evaluation.output_tokens
                verification = evaluation
                emitter.emit(
                    "verification/result",
                    round=verifications,
                    verdict=evaluation.verdict,
                    score=evaluation.score,
                    defects=list(evaluation.defects),
                    criteria=[
                        {
                            "criterion": result.criterion,
                            "met": result.met,
                            "evidence": result.evidence,
                        }
                        for result in evaluation.criteria
                    ],
                )
                if evaluation.verdict == "pass":
                    return finish("final_answer", answer=candidate)

                if verifications >= self.max_verifications:
                    return finish(
                        "verification_failed",
                        answer=candidate,
                        error=f"verification failed after {verifications} round(s)",
                    )
                emitter.emit(
                    "verification/feedback",
                    round=verifications,
                    feedback=evaluation.feedback,
                    defects=list(evaluation.defects),
                )
                feedback_message = Message(
                    role="user",
                    content=_feedback_text(verifications, evaluation),
                )
                append(feedback_message)
                emitter.emit(
                    "user/message",
                    step=step,
                    message=feedback_message.to_dict(),
                )
        except asyncio.CancelledError:
            return finish("cancelled", error="cancelled")
        except Exception as exc:
            return finish("model_error", error=f"{type(exc).__name__}: {exc}")

    def _system_prompt(self) -> str:
        suffix = self.policy.system_suffix.strip()
        if not suffix:
            return self.config.system
        return f"{self.config.system.rstrip()}\n\n{suffix}"

    async def _execute_tool(
        self,
        emitter: Emitter,
        ctx: ToolContext,
        call: ToolCall,
        step: int,
        append: MessageWriter,
        transcript: list[Message],
    ) -> None:
        args = call.args or _safe_args(call.raw_args)
        emitter.emit("tool/call", step=step, call_id=call.id, name=call.name, args=args)
        tool = self.tools.get(call.name)
        risk = getattr(tool, "risk", "read") if tool is not None else "read"
        context = PipelineContext(
            run_id=ctx.run_id,
            step=step,
            config=self.config,
            emitter=emitter,
            transcript=transcript,
            tools=self.tools,
            policy=self.policy,
            approver=self.approver,
        )
        pre_call = PreExecuteCall(
            context=context, call_id=call.id, name=call.name, args=args, risk=risk, step=step
        )
        try:
            decision = await run_waterfall(self._pre_execute_hooks, pre_call, _pre_execute_terminal)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a hook bug becomes an observation, not a crash
            await self._record_hook_error(emitter, call, step, append, "pre-execute", exc)
            return

        if decision.decision == "ask":
            outcome = await self._request_approval(
                emitter, ctx, call, step, args, decision.reason or "approval required"
            )
            if not outcome.approved:
                decision = deny(_deny_reason(outcome.by))
        if decision.decision == "deny":
            await self._record_denial(emitter, call, step, append, decision.reason)
            return
        if decision.args is not None:
            args = decision.args
            # Tools validate raw_args, so a rewritten call must carry both forms.
            call = replace(call, args=args, raw_args=json.dumps(args))

        started = time.monotonic()
        result = await self.tools.execute(call, ctx)
        elapsed_ms = int((time.monotonic() - started) * 1000)

        post_call = PostExecuteCall(
            context=context,
            call_id=call.id,
            name=call.name,
            args=args,
            is_error=result.is_error,
            content=result.content,
            step=step,
        )
        try:
            final = await run_waterfall(self._post_execute_hooks, post_call, _post_execute_terminal)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._record_hook_error(emitter, call, step, append, "post-execute", exc)
            return

        content = result.content if final.content is None else final.content
        is_error = result.is_error or final.is_error
        if final.blocked is not None:
            content = f"Blocked by post-execute hook: {final.blocked}"
            is_error = True
        emitter.emit(
            "tool/result",
            step=step,
            call_id=call.id,
            name=call.name,
            is_error=is_error,
            content=content,
            preview=content[:300],
            elapsed_ms=elapsed_ms,
        )
        append(
            Message(
                role="tool",
                content=content,
                tool_call_id=call.id,
                is_error=is_error,
            )
        )
        for extra in final.context:
            message = Message(role="user", content=extra)
            append(message)
            emitter.emit("user/message", step=step, message=message.to_dict())

    async def _record_hook_error(
        self,
        emitter: Emitter,
        call: ToolCall,
        step: int,
        append: MessageWriter,
        phase: str,
        exc: Exception,
    ) -> None:
        content = f"{phase} hook failed: {type(exc).__name__}: {exc}"
        emitter.emit(
            "tool/result",
            step=step,
            call_id=call.id,
            name=call.name,
            is_error=True,
            content=content,
            preview=content,
            elapsed_ms=0,
        )
        append(Message(role="tool", content=content, tool_call_id=call.id, is_error=True))

    async def _request_approval(
        self,
        emitter: Emitter,
        ctx: ToolContext,
        call: ToolCall,
        step: int,
        args: dict[str, object],
        reason: str,
    ) -> ApprovalOutcome:
        if self.approver is None:
            emitter.emit(
                "approval/unavailable",
                step=step,
                call_id=call.id,
                tool=call.name,
                reason="no approver is attached",
            )
            return ApprovalOutcome(False, "unavailable (no approver)")
        approval_id = uuid.uuid4().hex[:8]
        request = ApprovalRequest(
            run_id=ctx.run_id,
            call_id=call.id,
            approval_id=approval_id,
            tool=call.name,
            args=args,
            reason=reason,
            timeout_s=self.config.approval_timeout_s,
        )
        emitter.emit(
            "approval/requested",
            step=step,
            call_id=call.id,
            approval_id=approval_id,
            tool=call.name,
            args=args,
            reason=reason,
            timeout_s=self.config.approval_timeout_s,
        )
        try:
            outcome = await asyncio.wait_for(
                self.approver.request(request), timeout=self.config.approval_timeout_s
            )
        except TimeoutError:
            outcome = ApprovalOutcome(False, "timed out")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # an approver bug must not crash the run
            outcome = ApprovalOutcome(False, f"failed ({type(exc).__name__})")
        emitter.emit(
            "approval/resolved",
            step=step,
            call_id=call.id,
            approval_id=approval_id,
            tool=call.name,
            approved=outcome.approved,
            by=outcome.by,
        )
        return outcome

    async def _record_denial(
        self,
        emitter: Emitter,
        call: ToolCall,
        step: int,
        append: MessageWriter,
        reason: str,
    ) -> None:
        content = f"Policy {self.policy.name!r} denied {call.name}: {reason}"
        emitter.emit(
            "tool/result",
            step=step,
            call_id=call.id,
            name=call.name,
            is_error=True,
            preview=content,
            elapsed_ms=0,
            denied=True,
        )
        append(
            Message(
                role="tool",
                content=content,
                tool_call_id=call.id,
                is_error=True,
            )
        )


def _deny_reason(by: str) -> str:
    """Turn an approver outcome into an observation the model can understand."""
    if by == "timed out":
        return "approval timed out"
    if by.startswith("unavailable"):
        return f"approval {by}"
    if by.startswith("failed"):
        return f"approval {by}"
    return f"approval denied by {by}"


def _feedback_text(round_number: int, evaluation: Evaluation) -> str:
    """The message the generator receives after a failed evaluation."""
    lines = [f"Verifier feedback (round {round_number}): {evaluation.feedback}"]
    if evaluation.defects:
        lines.append("Defects:")
        lines.extend(f"- {defect}" for defect in evaluation.defects)
    unmet = [result.criterion for result in evaluation.criteria if not result.met]
    if unmet:
        lines.append("Unmet criteria: " + ", ".join(unmet))
    lines.append("Address the feedback, then finish with a corrected answer.")
    return "\n".join(lines)


async def _pre_step_terminal(call: PreStepCall) -> PreStepResult:
    del call
    return PreStepResult()


async def _pre_execute_terminal(call: PreExecuteCall) -> PreExecuteResult:
    del call
    return allow()


async def _post_execute_terminal(call: PostExecuteCall) -> PostExecuteResult:
    return PostExecuteResult(content=call.content, is_error=call.is_error)


def _safe_args(raw: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}
