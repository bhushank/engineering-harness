"""Tool registry: model-facing specs in, validated observations out.

The registry is the only place that executes tools, so every failure mode is
normalized into a `ToolResult(is_error=True)` observation instead of raising.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError

from harness.loop.types import Tool, ToolCall, ToolContext, ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {tool.name: tool for tool in tools}

    def add(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name=tool.name,
                description=tool.description,
                parameters=tool.args_model.model_json_schema(),
            )
            for tool in self._tools.values()
        ]

    async def execute(
        self, call: ToolCall, ctx: ToolContext, max_chars: int | None = None
    ) -> ToolResult:
        tool = self.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self._tools)) or "none"
            return ToolResult(f"Unknown tool {call.name!r}. Available tools: {known}.", True)
        try:
            args = tool.args_model.model_validate_json(call.raw_args or "{}")
        except ValidationError as exc:
            return ToolResult(f"Invalid arguments for {call.name}: {exc}", True)
        try:
            result = await tool.run(args, ctx)
        except Exception as exc:  # noqa: BLE001 - tool failures are observations
            return ToolResult(f"{type(exc).__name__}: {exc}", True)
        if max_chars is None:
            return result
        return ToolResult(_truncate(result.content, max_chars), result.is_error)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n[truncated: {len(text) - max_chars} chars omitted]"
