"""Chat response normalization and streaming marker handling."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

THINK_MARKERS = ("<think>", "</think>")



def response_mapping(value: object) -> dict[str, Any]:
    """Convert supported llama-cpp response objects into dictionaries."""
    if isinstance(value, dict):
        return value

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        return dumped if isinstance(dumped, dict) else {}

    legacy_dict = getattr(value, "dict", None)
    if callable(legacy_dict):
        dumped = legacy_dict()
        return dumped if isinstance(dumped, dict) else {}
    return {}


def content_to_text(content: object) -> str:
    """Extract text from string or text-part content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                value = part.get("text")
                if isinstance(value, str):
                    parts.append(value)
        return "".join(parts)
    return ""


def strip_stream_markers(
    text: str,
    final: bool = False,
    in_think: bool = False,
) -> tuple[str, str, bool]:
    """Remove complete reasoning segments, including markers split across chunks.

    Returns visible text, a possible partial marker suffix, and whether the
    parser is currently inside a hidden reasoning segment.
    """
    output: list[str] = []
    index = 0

    while index < len(text):
        marker = next(
            (item for item in THINK_MARKERS if text.startswith(item, index)),
            None,
        )
        if marker is not None:
            in_think = marker == "<think>"
            index += len(marker)
            continue

        remainder = text[index:]
        if not final and any(marker.startswith(remainder) for marker in THINK_MARKERS):
            return "".join(output), remainder, in_think

        if not in_think:
            output.append(text[index])
        index += 1

    return "".join(output), "", in_think


def strip_think_markers(text: str) -> str:
    """Remove private reasoning segments from a complete assistant response."""
    visible, _, _ = strip_stream_markers(text, final=True)
    return visible


def iter_chat_stream(
    response: object,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield visible text deltas and a final native-usage dictionary.

    Each yielded pair is (text_delta, usage_update). The final item may have an
    empty text delta and contain usage data.
    """
    response_dict = response_mapping(response)
    if response_dict:
        choices = response_dict.get("choices") or []
        if not choices:
            raise RuntimeError("The chat completion returned no choices.")
        choice = response_mapping(choices[0])
        message = response_mapping(choice.get("message"))
        text = strip_think_markers(content_to_text(message.get("content")))
        if text:
            yield text, {}
        usage = response_mapping(response_dict.get("usage"))
        yield "", usage
        return

    if isinstance(response, (str, bytes)) or not hasattr(response, "__iter__"):
        raise RuntimeError(
            "Unexpected chat-completion result: expected a response dictionary "
            "or stream iterator, received "
            f"{type(response).__name__}."
        )

    marker_carry = ""
    in_think = False
    usage: dict[str, Any] = {}
    received_text = False

    for raw_chunk in response:
        chunk = response_mapping(raw_chunk)
        if not chunk:
            continue
        chunk_usage = response_mapping(chunk.get("usage"))
        if chunk_usage:
            usage.update(chunk_usage)

        for raw_choice in chunk.get("choices") or []:
            choice = response_mapping(raw_choice)
            delta = response_mapping(choice.get("delta"))
            piece = content_to_text(delta.get("content"))
            if not piece:
                message = response_mapping(choice.get("message"))
                piece = content_to_text(message.get("content"))
            if not piece and isinstance(choice.get("text"), str):
                piece = choice["text"]
            if not piece:
                continue

            visible, marker_carry, in_think = strip_stream_markers(
                marker_carry + piece, in_think=in_think
            )
            if visible:
                received_text = True
                yield visible, {}

    if marker_carry:
        trailing, _, in_think = strip_stream_markers(
            marker_carry, final=True, in_think=in_think
        )
        if trailing:
            received_text = True
            yield trailing, {}

    if not received_text:
        raise RuntimeError(
            "The chat-completion stream produced no assistant text. Check the "
            "model chat handler and llama-cpp-python version."
        )
    yield "", usage
