"""File-read tool, confined to the configured workspace."""

from __future__ import annotations

from pydantic import BaseModel, Field

from harness.loop.types import ToolContext, ToolResult


class ReadFileArgs(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")
    max_bytes: int = Field(
        default=20_000,
        ge=1,
        le=200_000,
        description="Maximum number of bytes to read.",
    )


class ReadFile:
    name = "read_file"
    description = (
        "Read a UTF-8 text file from the workspace. The path is resolved against the "
        "workspace root and may not escape it."
    )
    args_model = ReadFileArgs
    risk = "read"

    async def run(self, args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
        root = ctx.cwd.resolve()
        target = (root / args.path).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"path {args.path!r} escapes the workspace")
        if not target.exists():
            raise FileNotFoundError(f"no such file: {args.path}")
        if not target.is_file():
            raise IsADirectoryError(f"not a file: {args.path}")
        raw = target.read_bytes()[: args.max_bytes]
        text = raw.decode("utf-8", errors="replace")
        if target.stat().st_size > args.max_bytes:
            text += f"\n[truncated at {args.max_bytes} bytes]"
        return ToolResult(text)
