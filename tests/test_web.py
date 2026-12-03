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
from harness.web.app import _event_stream, create_app


class SlowModel(ScriptedModel):
    """Delays the first turn long enough for a cancel request to land."""

    async def complete(self, **kwargs: object) -> AssistantTurn:  # type: ignore[override]
        await asyncio.sleep(2)
        return await super().complete(**kwargs)  # type: ignore[arg-type]


class DisconnectingRequest:
    """Minimal Request stand-in that reports the client as gone."""

    async def is_disconnected(self) -> bool:
        return True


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


PASS_JSON = json.dumps(
    {
        "verdict": "pass",
        "score": 4,
        "criteria": [{"criterion": "task_satisfied", "met": True, "evidence": "42"}],
        "defects": [],
        "feedback": "",
    }
)


def _verify_client(
    generator_turns: list[AssistantTurn], evaluator_turns: list[AssistantTurn]
) -> TestClient:
    cfg = Config(model="scripted", api_key="k")
    return TestClient(
        create_app(
            cfg,
            model_factory=lambda _cfg: ScriptedModel(generator_turns),
            evaluator_factory=lambda _cfg: ScriptedModel(evaluator_turns),
        )
    )


@pytest.fixture()
def client() -> Iterator[TestClient]:
    yield _client(_tool_turns())


def test_index_serves_ui(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "step 3" in res.text


def test_config_endpoint(client: TestClient) -> None:
    data = client.get("/api/config").json()
    assert data["model"] == "scripted"
    assert data["api_key_set"] is True
    assert data["policy"] == "auto"


def test_policies_endpoint(client: TestClient) -> None:
    data = client.get("/api/policies").json()
    names = {item["name"] for item in data["policies"]}
    assert names == {"auto", "read-only", "plan", "guarded", "ask-all"}
    assert data["default"] == "auto"


def test_run_lifecycle_and_sse(client: TestClient) -> None:
    res = client.post("/api/runs", json={"task": "what is 2+2?"})
    assert res.status_code == 202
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
    assert types[0] == "turn/start"
    assert types[-1] == "turn/end"
    assert "tool/result" in types
    assert "assistant/message" in types
    assert events[-1][1]["reason"] == "final_answer"
    assert events[-1][1]["answer"] == "4"
    assert [data["seq"] for _, data in events] == list(range(len(events)))
    assert {data["run_id"] for _, data in events} == {run_id}
    assert all(isinstance(data["ts"], float) for _, data in events)

    final_turn = [data for name, data in events if name == "assistant/message"][-1]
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
    assert types[-1] == "turn/end"


def test_start_rejected_without_api_key() -> None:
    client = TestClient(create_app(Config(model="gpt-4.1-mini")))
    res = client.post("/api/runs", json={"task": "hi"})
    assert res.status_code == 400
    assert "API key" in res.json()["detail"]


def test_max_steps_override() -> None:
    calls = tuple(
        AssistantTurn(
            content="",
            tool_calls=(ToolCall(f"c{i}", "calculator", f'{{"expression": "{i}+1"}}', {}),),
            stop_reason="tool_calls",
        )
        for i in range(5)
    )
    cfg = Config(model="scripted", api_key="k")
    client = TestClient(create_app(cfg, model_factory=lambda _cfg: ScriptedModel(list(calls))))
    res = client.post("/api/runs", json={"task": "loop", "max_steps": 2})
    assert res.status_code == 202
    snap = _wait_done(client, res.json()["run_id"])
    assert snap["reason"] == "max_steps"
    assert snap["steps"] == 2


async def test_sse_disconnect_cancels_run() -> None:
    cfg = Config(model="scripted", api_key="k")
    app = create_app(cfg, model_factory=lambda _cfg: SlowModel([AssistantTurn(content="x")]))
    store = app.state.store
    run = store.start("wait")
    await asyncio.sleep(0.05)

    chunks = [chunk async for chunk in _event_stream(run, DisconnectingRequest())]

    assert chunks[0].startswith("retry:")
    assert run.status == "finished"
    assert run.result is not None
    assert run.result.reason == "cancelled"


def test_concurrent_runs_are_isolated() -> None:
    client = _client([AssistantTurn(content="slow")], slow=True)
    a = client.post("/api/runs", json={"task": "A"}).json()["run_id"]
    b = client.post("/api/runs", json={"task": "B"}).json()["run_id"]
    time.sleep(0.2)
    for run_id in (a, b):
        assert client.post(f"/api/runs/{run_id}/cancel").status_code == 200

    assert _wait_done(client, a)["reason"] == "cancelled"
    assert _wait_done(client, b)["reason"] == "cancelled"

    for run_id in (a, b):
        events = _parse_sse(client.get(f"/api/runs/{run_id}/events").text)
        assert [data["seq"] for _, data in events] == list(range(len(events)))
        assert {data["run_id"] for _, data in events} == {run_id}


def _write_turns() -> list[AssistantTurn]:
    call = ToolCall(
        "w1",
        "write_file",
        '{"path": "out.txt", "content": "hello"}',
        {"path": "out.txt", "content": "hello"},
    )
    return [
        AssistantTurn(content="", tool_calls=(call,), stop_reason="tool_calls"),
        AssistantTurn(content="done"),
    ]


def _write_client(workspace) -> TestClient:  # noqa: ANN001
    cfg = Config(model="scripted", api_key="k", workspace=workspace)
    return TestClient(create_app(cfg, model_factory=lambda _cfg: ScriptedModel(_write_turns())))


def _wait_pending(client: TestClient, run_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = client.get(f"/api/runs/{run_id}").json()
        if snap["pending_approvals"]:
            return snap
        if snap["status"] != "running":
            raise AssertionError(f"run finished without asking for approval: {snap}")
        time.sleep(0.02)
    raise AssertionError("no approval request arrived in time")


def test_unknown_policy_is_rejected(tmp_path) -> None:
    client = _write_client(tmp_path)
    res = client.post("/api/runs", json={"task": "write", "policy": "nope"})
    assert res.status_code == 400
    assert "unknown policy" in res.json()["detail"]


def test_read_only_policy_denies_write(tmp_path) -> None:
    client = _write_client(tmp_path)
    res = client.post("/api/runs", json={"task": "write", "policy": "read-only"})
    assert res.status_code == 202
    snap = _wait_done(client, res.json()["run_id"])

    assert snap["reason"] == "final_answer"
    assert snap["policy"] == "read-only"
    assert not (tmp_path / "out.txt").exists()
    decisions = [e for e in snap["events"] if e["event"] == "hook/decision"]
    assert decisions and decisions[0]["outcome"] == "deny"


def test_guarded_policy_approval_flow(tmp_path) -> None:
    with _write_client(tmp_path) as client:
        res = client.post("/api/runs", json={"task": "write", "policy": "guarded"})
        assert res.status_code == 202
        run_id = res.json()["run_id"]

        snap = _wait_pending(client, run_id)
        pending = snap["pending_approvals"][0]
        assert pending["tool"] == "write_file"

        decided = client.post(
            f"/api/runs/{run_id}/approvals/{pending['approval_id']}",
            json={"approved": True},
        )
        assert decided.status_code == 200
        assert decided.json()["approved"] is True

        snap = _wait_done(client, run_id)
        assert snap["reason"] == "final_answer"
        assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "hello"
        types = [e["event"] for e in snap["events"]]
        assert "approval/requested" in types
        assert "approval/resolved" in types


def test_approval_denied(tmp_path) -> None:
    with _write_client(tmp_path) as client:
        run_id = client.post("/api/runs", json={"task": "write", "policy": "guarded"}).json()[
            "run_id"
        ]
        snap = _wait_pending(client, run_id)
        approval_id = snap["pending_approvals"][0]["approval_id"]
        client.post(f"/api/runs/{run_id}/approvals/{approval_id}", json={"approved": False})

        snap = _wait_done(client, run_id)
        assert snap["reason"] == "final_answer"
        assert not (tmp_path / "out.txt").exists()
        tool_msgs = [m for m in snap["events"] if m["event"] == "tool/result"]
        assert tool_msgs and "approval denied by human" in tool_msgs[0]["preview"]


def test_unknown_approval_is_404(tmp_path) -> None:
    client = _write_client(tmp_path)
    run_id = client.post("/api/runs", json={"task": "x"}).json()["run_id"]
    _wait_done(client, run_id)
    res = client.post(f"/api/runs/{run_id}/approvals/nope", json={"approved": True})
    assert res.status_code == 404


def test_verify_off_snapshot_has_no_verification() -> None:
    client = _client([AssistantTurn(content="42")])
    run_id = client.post("/api/runs", json={"task": "x"}).json()["run_id"]
    snap = _wait_done(client, run_id)
    assert snap["verification"] is None
    assert snap["verifications"] == 0
    assert not any(e["event"].startswith("verification") for e in snap["events"])


def test_verify_on_passes_first_round() -> None:
    with _verify_client(
        [AssistantTurn(content="42")], [AssistantTurn(content=PASS_JSON)]
    ) as client:
        run_id = client.post("/api/runs", json={"task": "x", "verify": True}).json()["run_id"]
        snap = _wait_done(client, run_id)
        assert snap["reason"] == "final_answer"
        assert snap["verifications"] == 1
        assert snap["verification"] is not None
        assert snap["verification"]["verdict"] == "pass"
        assert snap["verification"]["score"] == 4
        types = [e["event"] for e in snap["events"]]
        assert types[-3:] == ["verification/started", "verification/result", "turn/end"]


def test_verify_invalid_criteria_is_400() -> None:
    with _verify_client(
        [AssistantTurn(content="42")], [AssistantTurn(content=PASS_JSON)]
    ) as client:
        res = client.post("/api/runs", json={"task": "x", "verify": True, "criteria": "# comment"})
        assert res.status_code == 400
        assert "criteria" in res.json()["detail"]


def test_verify_with_criteria_reaches_evaluator() -> None:
    fail = json.dumps(
        {
            "verdict": "fail",
            "score": 1,
            "criteria": [{"criterion": "answers correctly", "met": False, "evidence": ""}],
            "defects": ["no supporting transcript"],
            "feedback": "quote the tool output",
        }
    )
    passed = json.dumps(
        {
            "verdict": "pass",
            "score": 4,
            "criteria": [
                {"criterion": "answers correctly", "met": True, "evidence": "assistant: 42"}
            ],
            "defects": [],
            "feedback": "",
        }
    )
    evaluator = ScriptedModel([AssistantTurn(content=fail), AssistantTurn(content=passed)])
    cfg = Config(model="scripted", api_key="k")
    app = create_app(
        cfg,
        model_factory=lambda _cfg: ScriptedModel(
            [AssistantTurn(content="41"), AssistantTurn(content="42")]
        ),
        evaluator_factory=lambda _cfg: evaluator,
    )
    with TestClient(app) as client:
        run_id = client.post(
            "/api/runs",
            json={"task": "x", "verify": True, "criteria": "- answers correctly"},
        ).json()["run_id"]
        snap = _wait_done(client, run_id)
        assert snap["reason"] == "final_answer"
        assert snap["verifications"] == 2
        types = [e["event"] for e in snap["events"]]
        assert "verification/feedback" in types
        second_prompt = evaluator.requests[-1]["messages"][0].content
        assert "answers correctly" in second_prompt


def test_hooks_file_rejects_run_and_is_reported(tmp_path) -> None:  # noqa: ANN001
    hook = tmp_path / "reject.py"
    hook.write_text(
        "from harness.pipeline import reject\n\n"
        "async def reject_all(call, next):\n"
        "    return reject('not now')\n",
        encoding="utf-8",
    )
    config = tmp_path / "hooks.toml"
    config.write_text(
        f'[[hooks]]\nphase = "pre_step"\npath = "{hook.as_posix()}:reject_all"\n',
        encoding="utf-8",
    )
    cfg = Config(model="scripted", api_key="k")
    app = create_app(cfg, model_factory=lambda _cfg: ScriptedModel([]), hooks_path=str(config))

    with TestClient(app) as client:
        assert client.get("/api/config").json()["hooks"] == {
            "pre_step": 1,
            "pre_execute": 0,
            "post_execute": 0,
        }
        response = client.post("/api/runs", json={"task": "anything"})
        assert response.status_code == 202
        done = _wait_done(client, response.json()["run_id"])

    assert done["status"] == "finished"
    assert done["reason"] == "rejected"
    assert done["error"] == "not now"


def test_bad_hooks_path_fails_app_creation(tmp_path) -> None:  # noqa: ANN001
    with pytest.raises(RuntimeError, match="hooks error"):
        create_app(Config(model="scripted", api_key="k"), hooks_path=str(tmp_path / "nope.toml"))
