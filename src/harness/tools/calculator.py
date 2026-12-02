"""Calculator tool: evaluates arithmetic safely via the `ast` module.

No `eval`, no names, no calls: only numeric literals, binary/unary operators.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from pydantic import BaseModel, Field

from harness.loop.types import ToolContext, ToolResult

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


class CalculatorArgs(BaseModel):
    expression: str = Field(
        description=(
            "Arithmetic expression, e.g. '2 * (3 + 4) ** 2'. "
            "Operators: + - * / // % ** and parentheses."
        )
    )


class Calculator:
    name = "calculator"
    description = (
        "Evaluate an arithmetic expression. Supports numbers, + - * / // % ** and "
        "parentheses. No variables or functions. Use it instead of doing arithmetic mentally."
    )
    args_model = CalculatorArgs
    risk = "read"

    async def run(self, args: CalculatorArgs, ctx: ToolContext) -> ToolResult:
        value = evaluate(args.expression)
        return ToolResult(_format(value))


def evaluate(expression: str) -> int | float:
    if not expression.strip():
        raise ValueError("empty expression")
    if len(expression) > 500:
        raise ValueError("expression too long")
    tree = ast.parse(expression, mode="eval")
    return _eval(tree.body)


def _eval(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value  # type: ignore[return-value]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval(node.left)
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        result = _BINOPS[type(node.op)](left, right)
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def _format(value: Any) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(value)
