"""Web layer tests: run lifecycle, SSE replay, cancellation, static page."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from harness.config import Config
from harness.loop.types import AssistantTurn, ToolCall
from harness.model.scripted import ScriptedModel
from harness.web.app import create_app


class SlowModel(ScriptedModel):
    """Delays the first turn long enough for a cancel request to land."""

    async def complete(self, **kwargs: object) -> AssistantTurn:  # type: ignore[override]
        await asyncio.sleep(2)
        return await super().complete(**kwargs)  # type: ignore[arg-type]


def _client(turns: list[AssistantTurn], *, slow: bool = False) -> TestClient:
    cfg = Config(model="scripted", api_key="k")
    factory = lambda _cfg: SlowModel(turns) if slow else ScriptedModel(turns)  # noqa: E731
    return TestClient(create_app(cfg, model_factory=factory))


def _tool_turns() -> list[AssistantTurn]:
    call = ToolCall("c1", "calculator", '{"expression": "2 + 2"}', {"expression": "2 + 2"})
    return [
        AssistantTurn(content="", tool_calls=(call,), stop_reason="tool_calls"),
        AssistantTurn(content="4"),
    ]


def _wait_done(client: TestClient, run_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = client.get(f"/api/runs/{run_id}").json()
        if snap["status"] != "running":
            return snap
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish in time")


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    name: str | None = None
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: ") and name is not None:
            events.append((name, json.loads(line[len("data: ") :])))
    return events


@pytest.fixture()
def client() -> Iterator[TestClient]:
    yield _client(_tool_turns())


def test_index_serves_ui(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "step 1" in res.text


def test_run_lifecycle_and_sse(client: TestClient) -> None:
    res = client.post("/api/runs", json={"task": "what is 2+2?"})
    assert res.status_code == 200
    run_id = res.json()["run_id"]

    snap = _wait_done(client, run_id)
    assert snap["answer"] == "4"
    assert snap["reason"] == "final_answer"
    assert snap["steps"] == 2

    stream = client.get(f"/api/runs/{run_id}/events")
    assert stream.status_code == 200
    assert stream.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(stream.text)

    types = [name for name, _ in events]
    assert types[0] == "run_started"
    assert types[-1] == "run_finished"
    assert "tool_finished" in types
    assert "assistant_turn" in types
    assert events[-1][1]["reason"] == "final_answer"
    assert events[-1][1]["answer"] == "4"

    final_turn = [data for name, data in events if name == "assistant_turn"][-1]
    assert final_turn["content"] == "4"


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/nope/events").status_code == 404
    assert client.post("/api/runs/nope/cancel").status_code == 404


def test_cancel_run() -> None:
    client = _client([AssistantTurn(content="slow")], slow=True)
    run_id = client.post("/api/runs", json={"task": "wait"}).json()["run_id"]
    time.sleep(0.15)
    res = client.post(f"/api/runs/{run_id}/cancel")
    assert res.status_code == 200
    snap = _wait_done(client, run_id)
    assert snap["reason"] == "cancelled"
    types = [name for name, _ in _parse_sse(client.get(f"/api/runs/{run_id}/events").text)]
    assert types[-1] == "run_finished"


def test_start_rejected_without_api_key() -> None:
    client = TestClient(create_app(Config(model="gpt-4.1-mini")))
    res = client.post("/api/runs", json={"task": "hi"})
    assert res.status_code == 400
    assert "API key" in res.json()["detail"]
