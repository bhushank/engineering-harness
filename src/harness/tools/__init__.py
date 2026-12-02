"""Built-in tools for the first harness."""

from harness.tools.calculator import Calculator
from harness.tools.read_file import ReadFile
from harness.tools.registry import ToolRegistry
from harness.tools.write_file import WriteFile


def default_registry() -> ToolRegistry:
    return ToolRegistry([Calculator(), ReadFile(), WriteFile()])


__all__ = ["Calculator", "ReadFile", "ToolRegistry", "WriteFile", "default_registry"]
