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
from harness.tools import default_registry

STATIC_DIR = Path(__file__).parent / "static"


class StartRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)


@dataclass
class Run:
    run_id: str
    task: str
    events: list[Event] = field(default_factory=list)
    result: LoopResult | None = None
    error: str | None = None
    status: str = "running"
    handle: asyncio.Task[None] | None = None

    def snapshot(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "run_id": self.run_id,
            "task": self.task,
            "status": self.status,
            "error": self.error,
            "events": [event.to_dict() for event in self.events],
        }
        if self.result is not None:
            data.update(
                {
                    "answer": self.result.answer,
                    "reason": self.result.reason,
                    "steps": self.result.steps,
                    "input_tokens": self.result.input_tokens,
                    "output_tokens": self.result.output_tokens,
                    "elapsed_ms": self.result.elapsed_ms,
                }
            )
        return data


class RunStore:
    def __init__(
        self,
        config: Config,
        model_factory: Callable[[Config], ModelClient] | None = None,
    ) -> None:
        self.config = config
        self.model_factory = model_factory
        self.runs: dict[str, Run] = {}

    def get(self, run_id: str) -> Run:
        run = self.runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Unknown run {run_id!r}")
        return run

    def start(self, task: str) -> Run:
        run = Run(run_id=uuid.uuid4().hex[:12], task=task)
        self.runs[run.run_id] = run
        run.handle = asyncio.create_task(self._execute(run))
        return run

    async def _execute(self, run: Run) -> None:
        try:
            model = (
                self.model_factory(self.config)
                if self.model_factory is not None
                else OpenAIClient.from_config(self.config)
            )
            loop = AgentLoop(
                model=model,
                tools=default_registry(),
                config=self.config,
                event_sinks=(run.events.append,),
            )
            run.result = await loop.run(run.task, run_id=run.run_id)
        except asyncio.CancelledError:
            run.error = "cancelled"
            run.events.append(Event("run_finished", {"reason": "cancelled", "error": "cancelled"}))
        except ModelError as exc:
            run.error = str(exc)
            run.events.append(Event("run_finished", {"reason": "model_error", "error": str(exc)}))
        except Exception as exc:  # defensive: never leave a run half-open
            run.error = f"{type(exc).__name__}: {exc}"
            run.events.append(Event("run_finished", {"reason": "model_error", "error": run.error}))
        finally:
            run.status = "finished"

    def cancel(self, run_id: str) -> Run:
        run = self.get(run_id)
        if run.handle is not None and not run.handle.done():
            run.handle.cancel()
        return run


def _sse(event: Event) -> str:
    payload = json.dumps(event.data, ensure_ascii=False)
    return f"event: {event.type}\ndata: {payload}\n\n"


async def _event_stream(run: Run, request: Request) -> AsyncIterator[str]:
    sent = 0
    yield "retry: 1000\n\n"
    while True:
        while sent < len(run.events):
            yield _sse(run.events[sent])
            sent += 1
        if run.status != "running" and sent >= len(run.events):
            return
        if await request.is_disconnected():
            return
        await asyncio.sleep(0.05)


def create_app(
    config: Config | None = None,
    model_factory: Callable[[Config], ModelClient] | None = None,
) -> FastAPI:
    cfg = config or Config.from_env()
    store = RunStore(cfg, model_factory=model_factory)
    app = FastAPI(title="harness", version="0.1.0")
    app.state.store = store

    @app.post("/api/runs")
    async def start_run(body: StartRunRequest) -> dict[str, str]:
        if store.model_factory is None and not cfg.has_api_key:
            raise HTTPException(
                status_code=400,
                detail="No API key found. Set AGENT_API_KEY or OPENAI_API_KEY.",
            )
        run = store.start(body.task)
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

    @app.get("/", response_class=FileResponse)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
