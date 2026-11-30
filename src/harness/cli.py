"""Command-line entry point: `harness "<task>"`, plus `--replay`."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from harness import __version__
from harness.config import Config
from harness.loop.agent_loop import AgentLoop, LoopResult
from harness.loop.transcript import Recorder, read_transcript, render_replay
from harness.model.openai_compat import OpenAIClient
from harness.tools import default_registry


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "web":
        return _serve(raw[1:])
    parser = argparse.ArgumentParser(
        prog="harness",
        description="A minimal ReAct agent harness. One task in, one transcript out.",
    )
    parser.add_argument("task", nargs="?", help="The task for the agent. Omit when using --replay.")
    parser.add_argument("--transcript", type=Path, help="Write a JSONL transcript to this path.")
    parser.add_argument("--replay", type=Path, metavar="PATH", help="Print a saved transcript.")
    parser.add_argument("--verbose", action="store_true", help="Show every event, not just turns.")
    parser.add_argument("--model", help="Override AGENT_MODEL.")
    parser.add_argument("--base-url", help="Override AGENT_BASE_URL.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    if args.replay is not None:
        if not args.replay.exists():
            print(f"no such transcript: {args.replay}", file=sys.stderr)
            return 2
        print(render_replay(read_transcript(args.replay)))
        return 0

    if not args.task:
        parser.error("a task is required unless --replay is used")

    cfg = Config.from_env()
    updates: dict[str, object] = {}
    if args.model:
        updates["model"] = args.model
    if args.base_url:
        updates["base_url"] = args.base_url.rstrip("/")
    if updates:
        cfg = cfg.model_copy(update=updates)

    if not cfg.has_api_key:
        print(
            "No API key found.\n"
            "Set AGENT_API_KEY (or OPENAI_API_KEY), or point AGENT_BASE_URL at a local "
            "OpenAI-compatible server. Offline tests use the scripted model; see README.",
            file=sys.stderr,
        )
        return 2

    try:
        result = asyncio.run(_run(cfg, args.task, args.transcript))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130

    print(format_timeline(result, verbose=args.verbose))
    print()
    print(f"answer: {result.answer}")
    print(
        f"reason: {result.reason}  steps={result.steps}  "
        f"tokens={result.input_tokens}/{result.output_tokens}  elapsed={result.elapsed_ms}ms"
    )
    if args.transcript:
        print(f"transcript: {args.transcript}")
    return 0 if result.reason == "final_answer" else 1


def _serve(argv: list[str]) -> int:
    """Run the FastAPI + SSE web UI: `harness web`."""
    import uvicorn

    from harness.web.app import create_app

    parser = argparse.ArgumentParser(prog="harness web", description="Serve the ReAct harness UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000).")
    args = parser.parse_args(argv)

    cfg = Config.from_env()
    status = "set" if cfg.has_api_key else "missing (runs will fail until AGENT_API_KEY is set)"
    print(f"harness web on http://{args.host}:{args.port}  model={cfg.model}  api_key={status}")
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level="info")
    return 0


async def _run(cfg: Config, task: str, transcript_path: Path | None) -> LoopResult:
    run_id = uuid.uuid4().hex[:12]
    recorder: Recorder | None = None
    if transcript_path is not None:
        recorder = Recorder(
            transcript_path,
            run_id=run_id,
            task=task,
            model=cfg.model,
            system=cfg.system,
        )
    sinks = (recorder.on_event,) if recorder else ()
    client = OpenAIClient.from_config(cfg)
    loop = AgentLoop(model=client, tools=default_registry(), config=cfg, event_sinks=sinks)
    try:
        result = await loop.run(
            task,
            run_id=run_id,
            on_message=recorder.on_message if recorder else None,
        )
    except BaseException:
        if recorder is not None:
            recorder.close()
        raise
    finally:
        await client.aclose()
    if recorder is not None:
        recorder.finish(result)
    return result


def format_timeline(result: LoopResult, *, verbose: bool = False) -> str:
    lines = [f"run {result.run_id}  model={result.model}"]
    for event in result.events:
        data = event.data
        if event.type == "model_requested" and verbose:
            lines.append(f"  model call {data['step']} ({data['message_count']} messages)")
        elif event.type == "assistant_turn":
            step = data["step"]
            if data.get("content"):
                lines.append(f"  step {step}  assistant: {data['content']}")
            for call in data.get("tool_calls") or []:
                lines.append(f"  step {step}  call {call['name']} {call['args']}")
        elif event.type == "tool_finished":
            mark = "error" if data.get("is_error") else "ok"
            preview = data.get("preview") or ""
            if not verbose:
                preview = preview.splitlines()[0][:160] if preview else ""
            lines.append(f"  step {data['step']}  result [{mark}] {preview}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
