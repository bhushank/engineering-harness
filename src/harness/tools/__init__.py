"""Built-in tools for the first harness."""

from harness.tools.calculator import Calculator
from harness.tools.read_file import ReadFile
from harness.tools.registry import ToolRegistry


def default_registry() -> ToolRegistry:
    return ToolRegistry([Calculator(), ReadFile()])


__all__ = ["Calculator", "ReadFile", "ToolRegistry", "default_registry"]
