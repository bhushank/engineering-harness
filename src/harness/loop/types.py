"""The contracts every other module codes against.

Nothing here executes anything; these are the shapes that make the loop testable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from harness.policy.types import ToolRisk

Role = Literal["system", "user", "assistant", "tool"]
StopReason = Literal[
    "final_answer",
    "max_steps",
    "budget_exhausted",
    "loop_detected",
    "cancelled",
    "model_error",
    "verification_failed",
    "rejected",
    "hook_error",
]

StopReasonValue: tuple[str, ...] = (
    "final_answer",
    "max_steps",
    "budget_exhausted",
    "loop_detected",
    "cancelled",
    "model_error",
    "verification_failed",
    "rejected",
    "hook_error",
)


class ModelError(RuntimeError):
    """Raised when the model transport fails in a way the loop cannot recover from."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    raw_args: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "raw_args": self.raw_args, "args": self.args}


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "is_error": self.is_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=data["role"],
            content=data.get("content"),
            tool_calls=tuple(ToolCall(**c) for c in data.get("tool_calls", [])),
            tool_call_id=data.get("tool_call_id"),
            is_error=bool(data.get("is_error", False)),
        )


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: Literal["final", "tool_calls", "max_tokens"] = "final"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ModelClient(Protocol):
    async def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn: ...


@dataclass(slots=True)
class ToolContext:
    cwd: Path
    run_id: str = ""


@dataclass(frozen=True, slots=True)
class ToolResult:
    content: str
    is_error: bool = False


class Tool(Protocol):
    name: str
    description: str
    args_model: type[BaseModel]
    risk: ToolRisk

    async def run(self, args: Any, ctx: ToolContext) -> ToolResult: ...
