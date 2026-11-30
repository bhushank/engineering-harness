"""Adapter tests: wire formatting and response parsing, no network."""

from __future__ import annotations

import pytest

from harness.loop.types import Message, ModelError, ToolCall
from harness.model.openai_compat import OpenAIClient


def test_parse_tool_call() -> None:
    data = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_a",
                            "type": "function",
                            "function": {"name": "calc", "arguments": '{"x": 1}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    turn = OpenAIClient.parse_response(data)
    assert turn.content is None
    assert turn.tool_calls == (ToolCall("call_a", "calc", '{"x": 1}', {"x": 1}),)
    assert (turn.input_tokens, turn.output_tokens) == (7, 3)
    assert turn.stop_reason == "tool_calls"


def test_parse_content_parts() -> None:
    data = {
        "choices": [
            {
                "message": {
                    "content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]
                },
                "finish_reason": "stop",
            }
        ]
    }
    turn = OpenAIClient.parse_response(data)
    assert turn.content == "hello"
    assert turn.stop_reason == "final"


def test_parse_length_is_max_tokens() -> None:
    data = {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]}
    assert OpenAIClient.parse_response(data).stop_reason == "max_tokens"


def test_parse_invalid_arguments_keeps_raw() -> None:
    data = {
        "choices": [
            {
                "message": {
                    "tool_calls": [{"id": "c", "function": {"name": "calc", "arguments": "{oops"}}]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    turn = OpenAIClient.parse_response(data)
    assert turn.tool_calls[0].raw_args == "{oops"
    assert turn.tool_calls[0].args == {}


def test_parse_missing_choices_raises() -> None:
    with pytest.raises(ModelError):
        OpenAIClient.parse_response({"choices": []})


async def test_to_wire_roundtrip() -> None:
    client = OpenAIClient(model="m", base_url="http://localhost/v1", api_key="k")
    try:
        messages = [
            Message(role="user", content="2+2?"),
            Message(
                role="assistant",
                content=None,
                tool_calls=(
                    ToolCall("c1", "calculator", '{"expression": "2+2"}', {"expression": "2+2"}),
                ),
            ),
            Message(role="tool", content="4", tool_call_id="c1"),
        ]
        wire = client.to_wire("be terse", messages)
    finally:
        await client.aclose()

    assert wire[0] == {"role": "system", "content": "be terse"}
    assert wire[1] == {"role": "user", "content": "2+2?"}
    assert wire[2]["tool_calls"][0]["function"] == {
        "name": "calculator",
        "arguments": '{"expression": "2+2"}',
    }
    assert wire[3] == {"role": "tool", "tool_call_id": "c1", "content": "4"}
