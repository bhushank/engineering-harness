"""OpenAI-compatible chat-completions adapter.

All HTTP knowledge lives here so the rest of the harness only sees
`complete(*, system, messages, tools) -> AssistantTurn`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import httpx

from harness.config import Config
from harness.loop.types import AssistantTurn, Message, ModelError, ToolCall, ToolSpec

RETRYABLE = {429, 500, 502, 503, 504}


class OpenAIClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    @classmethod
    def from_config(cls, cfg: Config) -> OpenAIClient:
        return cls(model=cfg.model, base_url=cfg.base_url, api_key=cfg.api_key)

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- wire format -------------------------------------------------------

    def to_wire(self, system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "assistant":
                item: dict[str, Any] = {"role": "assistant", "content": m.content}
                if m.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.raw_args},
                        }
                        for c in m.tool_calls
                    ]
                wire.append(item)
            elif m.role == "tool":
                wire.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id,
                        "content": m.content or "",
                    }
                )
            else:
                wire.append({"role": m.role, "content": m.content or ""})
        return wire

    @staticmethod
    def parse_response(data: dict[str, Any]) -> AssistantTurn:
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError(f"model returned no choices: {str(data)[:300]}") from exc
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):  # some providers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        calls: list[ToolCall] = []
        for i, raw in enumerate(message.get("tool_calls") or []):
            fn = raw.get("function") or {}
            args_text = fn.get("arguments") or "{}"
            if not isinstance(args_text, str):
                args_text = json.dumps(args_text)
            try:
                parsed = json.loads(args_text)
                args = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                args = {}
            calls.append(
                ToolCall(
                    id=raw.get("id") or f"call_{i}",
                    name=fn.get("name") or "",
                    raw_args=args_text,
                    args=args,
                )
            )
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason")
        if calls:
            stop: str = "tool_calls"
        elif finish in {"length", "max_tokens"}:
            stop = "max_tokens"
        else:
            stop = "final"
        return AssistantTurn(
            content=content,
            tool_calls=tuple(calls),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            stop_reason=stop,  # type: ignore[arg-type]
        )

    # -- transport ---------------------------------------------------------

    async def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.to_wire(system, messages),
        }
        if tools:
            body["tools"] = [t.to_openai() for t in tools]
            body["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self._client.post(
                    f"{self.base_url}/chat/completions", json=body, headers=headers
                )
            except httpx.TimeoutException as exc:
                raise ModelError("model request timed out") from exc
            except httpx.HTTPError as exc:
                raise ModelError(f"model request failed: {exc}") from exc
            if resp.status_code in RETRYABLE:
                last_exc = ModelError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                if attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
            if resp.status_code >= 400:
                raise ModelError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            try:
                data = resp.json()
            except ValueError as exc:
                raise ModelError("model returned invalid JSON") from exc
            return self.parse_response(data)

        raise last_exc or ModelError("model request failed")
