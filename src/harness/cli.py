"""Command-line entry point: `harness "<task>"`, plus `--replay`."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from harness import __version__
from harness.config import Config, load_dotenv
from harness.loop.agent_loop import AgentLoop, LoopResult
from harness.loop.transcript import Recorder, read_transcript, render_replay
from harness.model.openai_compat import OpenAIClient
from harness.pipeline import HookSet, PipelineError, load_hooks
from harness.policy import Policy, PolicyError, describe_builtins, resolve_policy
from harness.policy.console import ConsoleApprover
from harness.tools import default_registry
from harness.verify.criteria import criteria_from_text
from harness.verify.evaluator import ModelEvaluator


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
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
    parser.add_argument("--max-steps", type=int, help="Override AGENT_MAX_STEPS for this run.")
    parser.add_argument("--model", help="Override AGENT_MODEL.")
    parser.add_argument("--base-url", help="Override AGENT_BASE_URL.")
    parser.add_argument(
        "--policy",
        metavar="NAME_OR_PATH",
        help="Execution policy: auto, read-only, plan, guarded, ask-all, or a .toml file.",
    )
    parser.add_argument(
        "--list-policies",
        action="store_true",
        help="List the built-in execution policies and exit.",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Prompt on the terminal when a tool call asks for approval.",
    )
    parser.add_argument(
        "--hooks",
        metavar="PATH",
        help="TOML hook configuration for the pre-step/pre-execute/post-execute seams.",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run an independent evaluator before accepting the answer (default off).",
    )
    parser.add_argument(
        "--max-verifications",
        type=int,
        metavar="N",
        help="Maximum evaluator rounds when --verify is on (default AGENT_MAX_VERIFICATIONS=2).",
    )
    parser.add_argument(
        "--evaluator-model",
        metavar="NAME",
        help="Model for the evaluator (default AGENT_EVALUATOR_MODEL or the generator's model).",
    )
    criteria_group = parser.add_mutually_exclusive_group()
    criteria_group.add_argument(
        "--criteria-file",
        type=Path,
        metavar="PATH",
        help="Read acceptance criteria from a file of '- ' bullets.",
    )
    criteria_group.add_argument(
        "--criteria",
        metavar="TEXT",
        help="Inline acceptance criteria, one per line.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    if args.replay is not None:
        if not args.replay.exists():
            print(f"no such transcript: {args.replay}", file=sys.stderr)
            return 2
        print(render_replay(read_transcript(args.replay)))
        return 0

    if args.list_policies:
        for item in describe_builtins():
            print(f"{item['name']:<10} {item['default']:<6} {item['description']}")
        return 0

    if not args.task:
        parser.error("a task is required unless --replay is used")

    cfg = Config.from_env()
    try:
        policy: Policy = resolve_policy(args.policy if args.policy is not None else cfg.policy)
    except PolicyError as exc:
        print(f"policy error: {exc}", file=sys.stderr)
        return 2
    updates: dict[str, object] = {"policy": policy.name}
    if args.model:
        updates["model"] = args.model
    if args.base_url:
        updates["base_url"] = args.base_url.rstrip("/")
    if args.max_steps is not None:
        if args.max_steps < 1:
            parser.error("--max-steps must be at least 1")
        updates["max_steps"] = args.max_steps
    verify = cfg.verify if args.verify is None else args.verify
    if args.max_verifications is not None:
        if not 1 <= args.max_verifications <= 10:
            parser.error("--max-verifications must be between 1 and 10")
        updates["max_verifications"] = args.max_verifications
    if args.evaluator_model:
        updates["evaluator_model"] = args.evaluator_model
    updates["verify"] = verify
    criteria_text = ""
    if args.criteria_file is not None:
        try:
            criteria_text = args.criteria_file.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"criteria error: cannot read {args.criteria_file}: {exc}", file=sys.stderr)
            return 2
    elif args.criteria:
        criteria_text = args.criteria
    criteria = criteria_from_text(criteria_text) if criteria_text.strip() else ()
    if verify and criteria_text.strip() and not criteria:
        print("criteria error: no criteria found in the input", file=sys.stderr)
        return 2
    cfg = cfg.model_copy(update=updates)

    hooks: HookSet | None = None
    hooks_path = args.hooks or cfg.hooks_file
    if hooks_path:
        try:
            hooks = load_hooks(hooks_path)
        except PipelineError as exc:
            print(f"hooks error: {exc}", file=sys.stderr)
            return 2

    if not cfg.has_api_key:
        print(
            "No API key found.\n"
            "Set AGENT_API_KEY (or OPENAI_API_KEY), or point AGENT_BASE_URL at a local "
            "OpenAI-compatible server. Offline tests use the scripted model; see README.",
            file=sys.stderr,
        )
        return 2

    try:
        result = asyncio.run(
            _run(
                cfg,
                args.task,
                args.transcript,
                policy,
                ConsoleApprover() if args.approve else None,
                criteria=criteria,
                verify=verify,
                hooks=hooks,
                criteria_source=(
                    str(args.criteria_file)
                    if args.criteria_file is not None
                    else criteria_text.strip()
                ),
            )
        )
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
    if result.verification is not None:
        print(f"verdict: {result.verification.verdict}  verifications={result.verifications}")
    if args.transcript:
        print(f"transcript: {args.transcript}")
    return _exit_code(result.reason)


def _exit_code(reason: str) -> int:
    """0 answered, 2 stopped by a guardrail, 1 the run errored."""
    if reason == "final_answer":
        return 0
    if reason == "model_error":
        return 1
    return 2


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


async def _run(
    cfg: Config,
    task: str,
    transcript_path: Path | None,
    policy: Policy,
    approver: ConsoleApprover | None = None,
    *,
    criteria: tuple = (),
    verify: bool = False,
    hooks: HookSet | None = None,
    criteria_source: str = "",
) -> LoopResult:
    run_id = uuid.uuid4().hex[:12]
    recorder: Recorder | None = None
    if transcript_path is not None:
        recorder = Recorder(
            transcript_path,
            run_id=run_id,
            task=task,
            model=cfg.model,
            system=cfg.system,
            policy=policy.name,
            verify=verify,
            max_verifications=cfg.max_verifications,
            evaluator_model=cfg.evaluator_model,
            criteria=criteria_source,
        )
    sinks = (recorder.on_event,) if recorder else ()
    client = OpenAIClient.from_config(cfg)
    evaluator = None
    evaluator_client = None
    if verify:
        evaluator_client = OpenAIClient.from_config(
            cfg.model_copy(update={"model": cfg.evaluator_model or cfg.model})
        )
        evaluator = ModelEvaluator(evaluator_client)
    loop = AgentLoop(
        model=client,
        tools=default_registry(),
        config=cfg,
        event_sinks=sinks,
        policy=policy,
        approver=approver,
        evaluator=evaluator,
        criteria=criteria,
        hooks=hooks,
    )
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
        if evaluator_client is not None:
            await evaluator_client.aclose()
    if recorder is not None:
        recorder.finish(result)
    return result


def format_timeline(result: LoopResult, *, verbose: bool = False) -> str:
    lines = [f"run {result.run_id}  model={result.model}"]
    for event in result.events:
        data = event.data
        if event.type == "agent/request" and verbose:
            lines.append(f"  model call {data['step']} ({data['message_count']} messages)")
        elif event.type == "assistant/message":
            step = data["step"]
            if data.get("content"):
                lines.append(f"  step {step}  assistant: {data['content']}")
            for call in data.get("tool_calls") or []:
                lines.append(f"  step {step}  call {call['name']} {call['args']}")
        elif event.type == "hook/decision" and data.get("outcome") not in (None, "allow"):
            lines.append(
                f"  step {data['step']}  hook {data['outcome']} {data.get('tool', '')}: "
                f"{data.get('reason', '')}"
            )
        elif event.type == "approval/requested":
            lines.append(
                f"  step {data['step']}  approval requested for {data['tool']} ({data['reason']})"
            )
        elif event.type == "approval/resolved":
            mark = "approved" if data["approved"] else "denied"
            lines.append(f"  step {data['step']}  approval {mark} by {data['by']}")
        elif event.type == "verification/started":
            names = ", ".join(data.get("criteria") or [])
            lines.append(f"  verification {data['round']} started: {names}")
        elif event.type == "verification/result":
            defects = "; ".join(data.get("defects") or [])
            detail = f"  defects: {defects}" if (verbose and defects) else ""
            lines.append(
                f"  verification {data['round']} verdict: {data['verdict']} "
                f"(score {data['score']}){detail}"
            )
        elif event.type == "verification/feedback":
            lines.append(f"  verification {data['round']} feedback: {data['feedback']}")
        elif event.type == "tool/result":
            mark = "error" if data.get("is_error") else "ok"
            preview = data.get("preview") or ""
            if not verbose:
                preview = preview.splitlines()[0][:160] if preview else ""
            lines.append(f"  step {data['step']}  result [{mark}] {preview}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
