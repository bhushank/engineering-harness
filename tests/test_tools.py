"""Tool tests: validation, safety, workspace confinement, truncation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from harness.loop.types import ToolCall, ToolContext, ToolResult
from harness.tools.calculator import Calculator, evaluate
from harness.tools.read_file import ReadFile
from harness.tools.registry import ToolRegistry


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("7 // 2", 3),
        ("7 % 2", 1),
        ("2 ** 10", 1024),
        ("-3 + 5", 2),
        ("1.5 * 2", 3.0),
        ("2 * (3 + 4) ** 2", 98),
    ],
)
def test_evaluate(expression: str, expected: float) -> None:
    assert evaluate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('dir')",
        "open('f')",
        "x + 1",
        "2 ** 999",
        "",
    ],
)
def test_evaluate_rejects_unsafe_input(expression: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        evaluate(expression)


async def test_calculator_tool() -> None:
    registry = ToolRegistry([Calculator()])
    ctx = ToolContext(cwd=Path.cwd())
    ok = await registry.execute(ToolCall("c1", "calculator", '{"expression": "2 + 2"}'), ctx, 100)
    assert ok == ToolResult("4", False)
    err = await registry.execute(ToolCall("c2", "calculator", '{"expression": "1 / 0"}'), ctx, 100)
    assert err.is_error is True
    assert "division by zero" in err.content


async def test_registry_rejects_bad_arguments() -> None:
    registry = ToolRegistry([Calculator()])
    ctx = ToolContext(cwd=Path.cwd())
    missing = await registry.execute(ToolCall("c", "calculator", "{}"), ctx, 100)
    assert missing.is_error is True
    assert "Invalid arguments for calculator" in missing.content
    broken = await registry.execute(ToolCall("c", "calculator", "{oops"), ctx, 100)
    assert broken.is_error is True


async def test_registry_unknown_tool_lists_available() -> None:
    registry = ToolRegistry([Calculator()])
    result = await registry.execute(ToolCall("c", "nope", "{}"), ToolContext(cwd=Path.cwd()), 100)
    assert result.is_error is True
    assert "Unknown tool 'nope'" in result.content
    assert "calculator" in result.content


class _EmptyArgs(BaseModel):
    pass


class _BigTool:
    name = "big"
    description = "returns a lot of text"
    args_model = _EmptyArgs

    async def run(self, args: _EmptyArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult("x" * 100)


async def test_registry_truncates_observations() -> None:
    registry = ToolRegistry([_BigTool()])
    result = await registry.execute(ToolCall("c", "big", "{}"), ToolContext(cwd=Path.cwd()), 10)
    assert result.content.startswith("x" * 10)
    assert "[truncated: 90 chars omitted]" in result.content


async def test_read_file_inside_workspace(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello world", encoding="utf-8")
    registry = ToolRegistry([ReadFile()])
    ctx = ToolContext(cwd=tmp_path)
    result = await registry.execute(
        ToolCall("c", "read_file", json.dumps({"path": "notes.txt"})), ctx, 1000
    )
    assert result == ToolResult("hello world", False)


async def test_read_file_cannot_escape_workspace(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    registry = ToolRegistry([ReadFile()])
    ctx = ToolContext(cwd=sub)
    result = await registry.execute(
        ToolCall("c", "read_file", json.dumps({"path": "../secret.txt"})), ctx, 1000
    )
    assert result.is_error is True
    assert "escapes the workspace" in result.content


async def test_read_file_rejects_absolute_paths(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    registry = ToolRegistry([ReadFile()])
    result = await registry.execute(
        ToolCall("c", "read_file", json.dumps({"path": str(tmp_path / "notes.txt")})),
        ToolContext(cwd=sub),
        1000,
    )
    assert result.is_error is True


async def test_read_file_missing_and_directory(tmp_path: Path) -> None:
    registry = ToolRegistry([ReadFile()])
    ctx = ToolContext(cwd=tmp_path)
    missing = await registry.execute(
        ToolCall("c", "read_file", json.dumps({"path": "nope.txt"})), ctx, 1000
    )
    assert missing.is_error is True
    assert "no such file" in missing.content
    directory = await registry.execute(
        ToolCall("c", "read_file", json.dumps({"path": "."})), ctx, 1000
    )
    assert directory.is_error is True


async def test_read_file_truncates_at_max_bytes(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("hello world", encoding="utf-8")
    registry = ToolRegistry([ReadFile()])
    result = await registry.execute(
        ToolCall("c", "read_file", json.dumps({"path": "big.txt", "max_bytes": 5})),
        ToolContext(cwd=tmp_path),
        1000,
    )
    assert result.content.startswith("hello")
    assert "[truncated at 5 bytes]" in result.content


def test_tool_specs_are_json_schema() -> None:
    registry = ToolRegistry([Calculator(), ReadFile()])
    specs = {spec.name: spec for spec in registry.specs()}
    assert set(specs) == {"calculator", "read_file"}
    params = specs["calculator"].parameters
    assert params["required"] == ["expression"]
    assert "properties" in params
    wire = specs["calculator"].to_openai()
    assert wire["type"] == "function"
    assert wire["function"]["name"] == "calculator"
