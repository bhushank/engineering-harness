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
