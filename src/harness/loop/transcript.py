"""JSONL run transcripts: append-only, crash-tolerant, replayable.

One line per fact:
  kind=meta     -> how the run was configured
  kind=message  -> every transcript append (what the model saw / returned)
  kind=event    -> observability events in emission order
  kind=result   -> terminal outcome (absent if the process was killed)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from harness.events import upgrade_event
from harness.loop.types import Message


@dataclass(slots=True)
class TranscriptFile:
    meta: dict[str, Any] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None


class Recorder:
    """Writes lines as they happen so a Ctrl-C still leaves a readable file."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        task: str,
        model: str,
        system: str,
        policy: str = "auto",
        verify: bool = False,
        max_verifications: int = 2,
        evaluator_model: str = "",
        criteria: str = "",
    ) -> None:
        self.path = path
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO = path.open("w", encoding="utf-8")
        self._write(
            {
                "kind": "meta",
                "run_id": run_id,
                "task": task,
                "model": model,
                "system": system,
                "policy": policy,
                "verify": verify,
                "max_verifications": max_verifications,
                "evaluator_model": evaluator_model,
                "criteria": criteria,
                "started_at": time.time(),
            }
        )

    def _write(self, obj: dict[str, Any]) -> None:
        self._fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self._fh.flush()

    def on_message(self, message: Message) -> None:
        self._write({"kind": "message", "message": message.to_dict()})

    def on_event(self, event: Any) -> None:
        self._write({"kind": "event", "event": event.to_dict()})

    def finish(self, result: Any) -> None:
        self._write(
            {
                "kind": "result",
                "result": {
                    "run_id": result.run_id,
                    "answer": result.answer,
                    "reason": result.reason,
                    "steps": result.steps,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "elapsed_ms": result.elapsed_ms,
                    "error": result.error,
                    "verifications": result.verifications,
                    "verified": bool(result.verification and result.verification.verdict == "pass"),
                    "verdict": result.verification.verdict if result.verification else None,
                },
            }
        )
        self.close()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def read_transcript(path: Path) -> TranscriptFile:
    tf = TranscriptFile()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a partially written final line
        kind = obj.get("kind")
        if kind == "meta":
            tf.meta = obj
        elif kind == "message":
            tf.messages.append(Message.from_dict(obj["message"]))
        elif kind == "event":
            tf.events.append(upgrade_event(obj["event"]))
        elif kind == "result":
            tf.result = obj["result"]
    return tf


def _render_policy_events(events: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for event in events:
        name = event.get("event")
        if name == "hook/decision" and event.get("outcome") not in (None, "allow"):
            outcome = event.get("outcome")
            lines.append(f"policy: {outcome} {event.get('tool', '')}: {event.get('reason', '')}")
        elif name == "approval/requested":
            lines.append(f"approval requested: {event['tool']} ({event['reason']})")
        elif name == "approval/resolved":
            verb = "approved" if event.get("approved") else "denied"
            lines.append(f"approval {verb} by {event.get('by')}")
        elif name == "approval/unavailable":
            lines.append(f"approval unavailable: {event['tool']} ({event['reason']})")
    return lines


def _render_verification_events(events: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for event in events:
        name = event.get("event")
        if name == "verification/started":
            criteria = ", ".join(event.get("criteria") or [])
            lines.append(f"verification: round {event['round']} started ({criteria})")
        elif name == "verification/result":
            verdict = event.get("verdict")
            defects = "; ".join(event.get("defects") or [])
            suffix = f": {defects}" if defects else ""
            score = event.get("score")
            lines.append(f"verification: {verdict} (round {event['round']}, score {score}){suffix}")
        elif name == "verification/feedback":
            lines.append(
                f"verification: feedback (round {event['round']}): {event.get('feedback')}"
            )
    return lines


def render_replay(tf: TranscriptFile) -> str:
    meta = tf.meta
    header = (
        f"run {meta.get('run_id', '?')}  model={meta.get('model', '?')}  "
        f"policy={meta.get('policy', 'auto')}"
    )
    if meta.get("verify"):
        header += f"  verify={meta.get('max_verifications', '?')} rounds"
    lines = [
        header,
        f"task: {meta.get('task', '')}",
        "",
    ]
    for message in tf.messages[1:]:
        if message.role == "assistant":
            if message.content:
                lines.append(f"assistant: {message.content}")
            for call in message.tool_calls:
                lines.append(f"  -> {call.name} {call.raw_args}")
        elif message.role == "tool":
            mark = "[error] " if message.is_error else ""
            lines.append(f"  <- {mark}{(message.content or '').strip()}")
    policy_lines = _render_policy_events(tf.events)
    if policy_lines:
        lines.append("")
        lines.extend(policy_lines)
    verification_lines = _render_verification_events(tf.events)
    if verification_lines:
        lines.append("")
        lines.extend(verification_lines)
    lines.append("")
    if tf.result:
        lines.append(f"answer: {tf.result.get('answer')}")
        lines.append(
            "reason: {reason}  steps={steps}  tokens={input_tokens}/{output_tokens}  "
            "elapsed={elapsed_ms}ms".format(**tf.result)
        )
        if tf.result.get("verdict"):
            count = tf.result.get("verifications", 0)
            lines.append(f"verdict: {tf.result['verdict']}  verifications={count}")
    else:
        lines.append("(no result line; run was interrupted)")
    return "\n".join(lines)
