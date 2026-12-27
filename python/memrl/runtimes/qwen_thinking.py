"""Normalize Qwen thinking responses returned by OpenAI-compatible servers."""

from __future__ import annotations


def split_embedded_qwen_thinking(
    content: str,
    reasoning_content: str | None,
) -> tuple[str, str | None]:
    """Split servers that embed thinking in ``content`` before ``</think>``.

    Some SGLang Qwen chat-template responses omit ``reasoning_content`` and
    return the generated thinking prefix plus the final answer in ``content``.
    Preserve already-structured responses and malformed/incomplete prefixes.
    """
    if reasoning_content is not None or "</think>" not in content:
        return content, reasoning_content
    reasoning, _, answer = content.rpartition("</think>")
    answer = answer.strip()
    if not answer:
        return content, reasoning_content
    reasoning = reasoning.strip()
    if reasoning.startswith("<think>"):
        reasoning = reasoning[len("<think>") :].lstrip()
    return answer, reasoning or None
