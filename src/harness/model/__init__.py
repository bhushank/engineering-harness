"""Model clients: a scripted double and an OpenAI-compatible transport."""

from harness.loop.types import ModelError
from harness.model.openai_compat import OpenAIClient
from harness.model.scripted import ScriptedModel

__all__ = ["ModelError", "OpenAIClient", "ScriptedModel"]
