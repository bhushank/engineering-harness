"""Structured events: the harness's only observability seam.

Every meaningful step emits one event. Sinks are plain callables so the same
run can feed the CLI, a JSONL file, or an SSE stream without knowing about them.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"event": self.type, "at": self.at, **self.data}


EventSink = Callable[[Event], None]

# Step 4 renamed the flat events to the slash vocabulary. New code emits only
# the new names; the transcript reader upgrades old files on read so existing
# JSONL transcripts still replay.
LEGACY_EVENT_ALIASES = {
    "run_started": "turn/start",
    "model_requested": "agent/request",
    "assistant_turn": "assistant/message",
    "tool_started": "tool/call",
    "tool_finished": "tool/result",
    "run_finished": "turn/end",
    "policy_decision": "hook/decision",
    "verification_started": "verification/started",
    "verification_result": "verification/result",
    "verification_feedback": "verification/feedback",
    "approval_requested": "approval/requested",
    "approval_resolved": "approval/resolved",
    "approval_unavailable": "approval/unavailable",
}


def upgrade_event(event: dict[str, Any]) -> dict[str, Any]:
    """Rewrite a legacy event dict to the current vocabulary (payload included)."""
    name = event.get("event")
    upgraded = dict(event)
    if name == "policy_decision":
        upgraded["event"] = "hook/decision"
        if "decision" in upgraded:
            upgraded["outcome"] = upgraded.pop("decision")
        upgraded.setdefault("phase", "tools/pre-execute")
    elif name in LEGACY_EVENT_ALIASES:
        upgraded["event"] = LEGACY_EVENT_ALIASES[name]
    return upgraded


class Emitter:
    """Fan-out for events. A failing sink must never break the run."""

    def __init__(self) -> None:
        self._sinks: list[EventSink] = []

    def subscribe(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    def emit(self, event_type: str, **data: Any) -> Event:
        event = Event(event_type, data)
        for sink in self._sinks:
            try:
                sink(event)
            except Exception:  # noqa: BLE001 - observability must not take the run down
                pass
        return event
