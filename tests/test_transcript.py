"""Transcript tests: round-trip, crash tolerance, replay, CLI wiring."""

from __future__ import annotations

from pathlib import Path

from harness.cli import format_timeline, main
from harness.config import Config
from harness.loop.agent_loop import AgentLoop
from harness.loop.transcript import Recorder, read_transcript, render_replay
from harness.loop.types import AssistantTurn, ToolCall
from harness.model.scripted import ScriptedModel
from harness.tools import default_registry


def _turn(content: str, calls: tuple[ToolCall, ...] = (), **kwargs: object) -> AssistantTurn:
    return AssistantTurn(content=content, tool_calls=calls, **kwargs)  # type: ignore[arg-type]


async def _scripted_run(path: Path, turns: list[AssistantTurn]) -> tuple[AgentLoop, object]:
    cfg = Config(model="scripted", api_key="k")
    recorder = Recorder(path, run_id="r1", task="hi", model=cfg.model, system=cfg.system)
    loop = AgentLoop(
        model=ScriptedModel(turns),
        tools=default_registry(),
        config=cfg,
        event_sinks=(recorder.on_event,),
    )
    result = await loop.run("hi", run_id="r1", on_message=recorder.on_message)
    recorder.finish(result)
    return loop, result


async def test_transcript_roundtrip(tmp_path: Path) -> None:
    calls = (ToolCall("c1", "calculator", '{"expression": "2 + 2"}', {"expression": "2 + 2"}),)
    path = tmp_path / "run.jsonl"
    _, result = await _scripted_run(
        path,
        [_turn("", calls, stop_reason="tool_calls"), _turn("4")],
    )
    tf = read_transcript(path)

    assert tf.meta["run_id"] == "r1"
    assert tf.meta["task"] == "hi"
    assert tf.messages == list(result.transcript)  # type: ignore[attr-defined]
    assert tf.result is not None
    assert tf.result["answer"] == "4"
    assert tf.result["reason"] == "final_answer"
    assert [e["event"] for e in tf.events] == [e.type for e in result.events]  # type: ignore[attr-defined]


async def test_transcript_tolerates_partial_final_line(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    _, result = await _scripted_run(path, [_turn("done")])
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"kind": "message", "message": {"role": "assi')
    tf = read_transcript(path)
    assert len(tf.messages) == len(result.transcript)  # type: ignore[attr-defined]
    assert tf.result is not None


async def test_render_replay_and_cli(tmp_path: Path, capsys) -> None:
    path = tmp_path / "run.jsonl"
    await _scripted_run(path, [_turn("done")])

    text = render_replay(read_transcript(path))
    assert "answer: done" in text
    assert "reason: final_answer" in text

    assert main(["--replay", str(path)]) == 0
    out = capsys.readouterr().out
    assert "run r1" in out
    assert "answer: done" in out


async def test_format_timeline_shows_turns_and_tools(tmp_path: Path) -> None:
    calls = (ToolCall("c1", "calculator", '{"expression": "2 + 2"}', {"expression": "2 + 2"}),)
    _, result = await _scripted_run(
        tmp_path / "run.jsonl",
        [_turn("", calls, stop_reason="tool_calls"), _turn("4")],
    )
    text = format_timeline(result)  # type: ignore[arg-type]
    assert "call calculator" in text
    assert "result [ok] 4" in text
    assert "assistant: 4" in text


def test_cli_without_api_key(monkeypatch, capsys, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("AGENT_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert main(["do something"]) == 2
    assert "No API key found" in capsys.readouterr().err


def test_recorder_creates_missing_parent_directory(tmp_path: Path) -> None:
    from harness.loop.transcript import Recorder, read_transcript

    path = tmp_path / "nested" / "run.jsonl"
    recorder = Recorder(path, run_id="r", task="t", model="m", system="s")
    recorder.close()
    transcript = read_transcript(path)
    assert transcript.meta["run_id"] == "r"
    assert transcript.meta["task"] == "t"
