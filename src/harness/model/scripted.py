"""Deterministic model double.

ScriptedModel lets the whole harness (loop, tools, CLI, web, transcript) be tested
offline: every response is declared up front, so assertions are exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from harness.loop.types import AssistantTurn, Message, ModelError, ToolSpec


class ScriptedModel:
    def __init__(self, turns: Sequence[AssistantTurn], *, repeat_last: bool = False) -> None:
        self._turns = list(turns)
        self._index = 0
        self.repeat_last = repeat_last
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        self.requests.append({"system": system, "messages": list(messages), "tools": list(tools)})
        if self._index < len(self._turns):
            turn = self._turns[self._index]
            self._index += 1
            return turn
        if self.repeat_last and self._turns:
            return self._turns[-1]
        raise ModelError("scripted model exhausted")

    @property
    def calls(self) -> int:
        return len(self.requests)
