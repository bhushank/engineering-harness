"""File-write tool, confined to the workspace.

The first mutating tool: it gives ``read-only``, ``plan`` and ``guarded`` something
real to protect, and is the vehicle for approval tests.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from harness.loop.types import ToolContext, ToolResult

MAX_CONTENT_BYTES = 100_000


class WriteFileArgs(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")
    content: str = Field(description="UTF-8 text to write.")
    overwrite: bool = Field(
        default=False,
        description="Replace the file if it already exists.",
    )


class WriteFile:
    name = "write_file"
    description = (
        "Write a UTF-8 text file inside the workspace. Refuses to create files outside "
        "the workspace or to replace an existing file unless overwrite is true."
    )
    args_model = WriteFileArgs
    risk = "write"

    async def run(self, args: WriteFileArgs, ctx: ToolContext) -> ToolResult:
        root = ctx.cwd.resolve()
        target = (root / args.path).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"path {args.path!r} escapes the workspace")
        if target.is_dir():
            raise IsADirectoryError(f"not a file: {args.path}")
        if target.exists() and not args.overwrite:
            raise FileExistsError(f"file exists: {args.path} (set overwrite=true to replace it)")
        data = args.content.encode("utf-8")
        if len(data) > MAX_CONTENT_BYTES:
            raise ValueError(f"content too large: {len(data)} bytes (max {MAX_CONTENT_BYTES})")
        target.write_bytes(data)
        return ToolResult(f"wrote {len(data)} bytes to {args.path}")
