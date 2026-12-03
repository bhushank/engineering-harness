"""FastAPI + SSE web interface for the ReAct loop."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from harness.config import Config
from harness.events import Event
from harness.loop.agent_loop import AgentLoop, LoopResult
from harness.loop.types import ModelClient, ModelError
from harness.model.openai_compat import OpenAIClient
from harness.pipeline import HookSet, PipelineError, describe_hooks, load_hooks
from harness.policy import (
    ApprovalOutcome,
    ApprovalRequest,
    Policy,
    PolicyError,
    describe_builtins,
    resolve_policy,
)
from harness.tools import default_registry
from harness.verify.criteria import criteria_from_text
from harness.verify.evaluator import ModelEvaluator
from harness.verify.types import Criterion, Evaluator

STATIC_DIR = Path(__file__).parent / "static"


class StartRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)
    max_steps: int | None = Field(default=None, ge=1, le=100)
    policy: str | None = Field(default=None, description="Built-in policy name.")
    verify: bool = Field(default=False, description="Run an evaluator before accepting the answer.")
    criteria: str | None = Field(default=None, max_length=20_000)


class ApprovalDecision(BaseModel):
    approved: bool


@dataclass
class Run:
    run_id: str
    task: str
    policy: str = "auto"
    verify: bool = False
    events: list[Event] = field(default_factory=list)
    result: LoopResult | None = None
    error: str | None = None
    status: str = "running"
    handle: asyncio.Task[None] | None = None
    pending: dict[str, tuple[asyncio.Future[ApprovalOutcome], ApprovalRequest]] = field(
        default_factory=dict
    )

    def snapshot(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "run_id": self.run_id,
            "task": self.task,
            "policy": self.policy,
            "verify": self.verify,
            "status": self.status,
            "error": self.error,
            "events": [event.to_dict() for event in self.events],
            "pending_approvals": [
                {
                    "approval_id": approval_id,
                    "tool": request.tool,
                    "args": request.args,
                    "reason": request.reason,
                }
                for approval_id, (future, request) in self.pending.items()
                if not future.done()
            ],
        }
        if self.result is not None:
            data.update(
                {
                    "answer": self.result.answer,
                    "reason": self.result.reason,
                    "error": self.result.error or self.error,
                    "steps": self.result.steps,
                    "input_tokens": self.result.input_tokens,
                    "output_tokens": self.result.output_tokens,
                    "elapsed_ms": self.result.elapsed_ms,
                    "verifications": self.result.verifications,
                    "verification": (
                        {
                            "verdict": self.result.verification.verdict,
                            "score": self.result.verification.score,
                            "defects": list(self.result.verification.defects),
                            "criteria": [
                                {
                                    "criterion": item.criterion,
                                    "met": item.met,
                                    "evidence": item.evidence,
                                }
                                for item in self.result.verification.criteria
                            ],
                        }
                        if self.result.verification is not None
                        else None
                    ),
                }
            )
        return data


class _WebApprover:
    """Bridges the loop's Approver protocol to HTTP decisions."""

    def __init__(self, run: Run) -> None:
        self.run = run

    async def request(self, request: ApprovalRequest) -> ApprovalOutcome:
        future: asyncio.Future[ApprovalOutcome] = asyncio.get_running_loop().create_future()
        self.run.pending[request.approval_id] = (future, request)
        try:
            return await future
        finally:
            self.run.pending.pop(request.approval_id, None)


class RunStore:
    def __init__(
        self,
        config: Config,
        model_factory: Callable[[Config], ModelClient] | None = None,
        evaluator_factory: Callable[[Config], ModelClient] | None = None,
        hooks: HookSet | None = None,
    ) -> None:
        self.config = config
        self.model_factory = model_factory
        self.evaluator_factory = evaluator_factory
        self.hooks = hooks
        self.runs: dict[str, Run] = {}

    def get(self, run_id: str) -> Run:
        run = self.runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Unknown run {run_id!r}")
        return run

    def start(
        self,
        task: str,
        *,
        max_steps: int | None = None,
        policy: Policy | None = None,
        verify: bool = False,
        criteria: tuple[Criterion, ...] = (),
    ) -> Run:
        policy_name = policy.name if policy is not None else self.config.policy
        run = Run(run_id=uuid.uuid4().hex[:12], task=task, policy=policy_name, verify=verify)
        self.runs[run.run_id] = run
        updates: dict[str, object] = {"policy": policy_name, "verify": verify}
        if max_steps is not None:
            updates["max_steps"] = max_steps
        cfg = self.config.model_copy(update=updates)
        run.handle = asyncio.create_task(self._execute(run, cfg, policy, criteria))
        return run

    async def _execute(
        self,
        run: Run,
        cfg: Config,
        policy: Policy | None,
        criteria: tuple[Criterion, ...] = (),
    ) -> None:
        evaluator: Evaluator | None = None
        evaluator_client: ModelClient | None = None
        try:
            if cfg.verify:
                evaluator_client = (
                    self.evaluator_factory(cfg)
                    if self.evaluator_factory is not None
                    else OpenAIClient.from_config(
                        cfg.model_copy(update={"model": cfg.evaluator_model or cfg.model})
                    )
                )
                evaluator = ModelEvaluator(evaluator_client)
            model = (
                self.model_factory(cfg)
                if self.model_factory is not None
                else OpenAIClient.from_config(cfg)
            )
            loop = AgentLoop(
                model=model,
                tools=default_registry(),
                config=cfg,
                event_sinks=(run.events.append,),
                policy=policy,
                approver=_WebApprover(run),
                evaluator=evaluator,
                criteria=criteria,
                hooks=self.hooks,
            )
            run.result = await loop.run(run.task, run_id=run.run_id)
        except asyncio.CancelledError:
            run.error = "cancelled"
            run.events.append(Event("turn/end", {"reason": "cancelled", "error": "cancelled"}))
        except ModelError as exc:
            run.error = str(exc)
            run.events.append(Event("turn/end", {"reason": "model_error", "error": str(exc)}))
        except Exception as exc:  # defensive: never leave a run half-open
            run.error = f"{type(exc).__name__}: {exc}"
            run.events.append(Event("turn/end", {"reason": "model_error", "error": run.error}))
        finally:
            run.status = "finished"
            if evaluator_client is not None and hasattr(evaluator_client, "aclose"):
                await evaluator_client.aclose()

    def cancel(self, run_id: str) -> Run:
        run = self.get(run_id)
        if run.handle is not None and not run.handle.done():
            run.handle.cancel()
        return run

    def resolve_approval(self, run_id: str, approval_id: str, approved: bool) -> ApprovalOutcome:
        run = self.get(run_id)
        entry = run.pending.get(approval_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown approval {approval_id!r}")
        future, _request = entry
        outcome = ApprovalOutcome(approved=approved, by="human")
        if not future.done():
            future.set_result(outcome)
        return outcome


def _sse(event: Event, *, seq: int, run_id: str) -> str:
    payload = json.dumps(
        {"seq": seq, "run_id": run_id, "ts": event.at, **event.data}, ensure_ascii=False
    )
    return f"event: {event.type}\ndata: {payload}\n\n"


async def _event_stream(run: Run, request: Request) -> AsyncIterator[str]:
    sent = 0
    yield "retry: 1000\n\n"
    while True:
        while sent < len(run.events):
            yield _sse(run.events[sent], seq=sent, run_id=run.run_id)
            sent += 1
        if run.status != "running" and sent >= len(run.events):
            return
        if await request.is_disconnected():
            if run.status == "running" and run.handle is not None:
                run.handle.cancel()
                try:
                    await run.handle
                except asyncio.CancelledError:
                    pass
            return
        await asyncio.sleep(0.05)


def create_app(
    config: Config | None = None,
    model_factory: Callable[[Config], ModelClient] | None = None,
    evaluator_factory: Callable[[Config], ModelClient] | None = None,
    hooks_path: str | None = None,
) -> FastAPI:
    cfg = config or Config.from_env()
    hooks: HookSet | None = None
    source = hooks_path or cfg.hooks_file
    if source:
        try:
            hooks = load_hooks(source)
        except PipelineError as exc:
            raise RuntimeError(f"hooks error: {exc}") from exc
    store = RunStore(
        cfg, model_factory=model_factory, evaluator_factory=evaluator_factory, hooks=hooks
    )
    app = FastAPI(title="harness", version="0.1.0")
    app.state.store = store
    app.state.hooks = hooks

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "model": cfg.model,
            "base_url": cfg.base_url,
            "api_key_set": cfg.has_api_key,
            "policy": cfg.policy,
            "hooks": describe_hooks(hooks) if hooks is not None else None,
        }

    @app.get("/api/policies")
    async def get_policies() -> dict[str, Any]:
        return {"policies": describe_builtins(), "default": cfg.policy}

    @app.post("/api/runs", status_code=202)
    async def start_run(body: StartRunRequest) -> dict[str, str]:
        if store.model_factory is None and not cfg.has_api_key:
            raise HTTPException(
                status_code=400,
                detail="No API key found. Set AGENT_API_KEY or OPENAI_API_KEY.",
            )
        policy: Policy | None = None
        if body.policy:
            try:
                policy = resolve_policy(body.policy)
            except PolicyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        criteria = criteria_from_text(body.criteria) if body.criteria else ()
        if body.criteria and body.criteria.strip() and not criteria:
            raise HTTPException(
                status_code=400, detail="criteria error: no criteria found in the input"
            )
        run = store.start(
            body.task,
            max_steps=body.max_steps,
            policy=policy,
            verify=body.verify,
            criteria=criteria,
        )
        return {"run_id": run.run_id}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        return store.get(run_id).snapshot()

    @app.get("/api/runs/{run_id}/events")
    async def stream_events(run_id: str, request: Request) -> StreamingResponse:
        run = store.get(run_id)
        return StreamingResponse(
            _event_stream(run, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        run = store.cancel(run_id)
        return {"run_id": run.run_id, "status": run.status}

    @app.post("/api/runs/{run_id}/approvals/{approval_id}")
    async def decide_approval(
        run_id: str, approval_id: str, body: ApprovalDecision
    ) -> dict[str, Any]:
        outcome = store.resolve_approval(run_id, approval_id, body.approved)
        return {
            "run_id": run_id,
            "approval_id": approval_id,
            "approved": outcome.approved,
        }

    @app.get("/", response_class=FileResponse)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
