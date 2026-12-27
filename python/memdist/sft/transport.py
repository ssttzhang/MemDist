"""Decode complete OpenAI text/function-call responses from preserved bytes."""

from __future__ import annotations

import json
from typing import Any

from memdist.sft.native import NativeMessage


def _reasoning(message: dict[str, Any]) -> str | None:
    standard, alternate = message.get("reasoning_content"), message.get("reasoning")
    for field in (standard, alternate):
        if field is not None and not isinstance(field, str):
            raise ValueError("provider reasoning must be text")
    if standard and alternate and standard != alternate:
        raise ValueError("conflicting provider reasoning fields")
    value = standard or alternate
    if value is not None and not isinstance(value, str):
        raise ValueError("provider reasoning must be text")
    return value


def _completed(message: dict[str, Any], finish: str | None) -> NativeMessage:
    if finish not in {"stop", "tool_calls"}:
        raise ValueError(f"incomplete policy response: finish_reason={finish!r}")
    # Servers may attach unrelated metadata; keep the model's actual output fields.
    return NativeMessage.model_validate(
        {
            "role": "assistant",
            "content": message.get("content"),
            "reasoning_content": _reasoning(message),
            "tool_calls": message.get("tool_calls") or (),
        }
    )


def decode_response(raw: bytes) -> NativeMessage:
    """Join transport chunks before decoding; support JSON and SSE function deltas."""
    text = raw.decode("utf-8")
    if text.lstrip().startswith("{"):
        document = json.loads(text)
        choices = document.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("expected exactly one policy response choice")
        return _completed(choices[0]["message"], choices[0].get("finish_reason"))

    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finish: str | None = None
    done = False
    for event in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(
            line[5:].lstrip(" ") for line in event.splitlines() if line.startswith("data:")
        )
        if not data:
            continue
        if done:
            raise ValueError("provider data follows terminal DONE")
        if data == "[DONE]":
            done = True
            continue
        document = json.loads(data)
        if "error" in document:
            raise ValueError("provider response contains an error")
        choices = document.get("choices", [])
        if not choices:
            continue  # usage-only event
        if len(choices) != 1 or choices[0].get("index", 0) != 0:
            raise ValueError("expected exactly one policy response choice")
        choice = choices[0]
        delta = choice.get("delta", {})
        if finish is not None:
            raise ValueError("provider choice follows its terminal finish")
        for field, parts in (("content", content), ("reasoning_content", reasoning)):
            value = _reasoning(delta) if field == "reasoning_content" else delta.get(field)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError(f"non-text {field} in native policy response")
                parts.append(value)
        for fragment in delta.get("tool_calls") or ():
            index = fragment.get("index")
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError("tool delta requires a nonnegative index")
            call = calls.setdefault(
                index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
            if fragment.get("type", "function") != "function":
                raise ValueError("only function tools are supported")
            if fragment.get("id"):
                if call["id"] and call["id"] != fragment["id"]:
                    raise ValueError("tool delta changed its call identity")
                call["id"] = fragment["id"]
            function = fragment.get("function", {})
            for field in ("name", "arguments"):
                part = function.get(field)
                if part is not None:
                    if not isinstance(part, str):
                        raise ValueError("tool delta fields must be text")
                    call["function"][field] += part
        finish = choice.get("finish_reason")
    if not done:
        raise ValueError("SSE policy response is missing terminal DONE")
    if sorted(calls) != list(range(len(calls))):
        raise ValueError("tool delta indices are not contiguous")
    return _completed(
        {
            "content": "".join(content),
            "reasoning_content": "".join(reasoning) or None,
            "tool_calls": [calls[index] for index in sorted(calls)],
        },
        finish,
    )
