"""Chat response normalization and streaming marker handling."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

# Reasoning delimiters used by local GGUF templates and OpenAI-compatible
# serving layers. Channel markers are represented as transitions so that a
# Qwen/Harmony-style analysis channel is hidden and the final channel is shown.
THINKING_START_MARKERS = (
    "<|begin_of_thought|>",
    "<|start_of_thought|>",
    "<|begin_of_reasoning|>",
    "<|start_of_reasoning|>",
    "<|start_thinking|>",
    "<|im_start|>assistant/analysis",
    "<|channel|>analysis",
    "<|channel>analysis",
    "<|channel|>reasoning",
    "<|channel>reasoning",
    "<|channel|>justify",
    "<|channel>justify",
    "<|channel|>confidence",
    "<|channel>confidence",
    "<|meta_sep|>analysis",
    "<|meta_sep|>reasoning",
    "<|meta_sep|>justify",
    "<|meta_sep|>confidence",
    "<|analysis|>",
    "<analysis>",
    "<thinking>",
    "<|thinking|>",
    "<|reasoning|>",
    "<|thought|>",
    "<|think|>",
    "<think>",
)
THINKING_END_MARKERS = (
    "<|end_of_thought|>",
    "<|end_of_reasoning|>",
    "<|stop_thinking|>",
    "<|im_start|>assistant/final",
    "<|channel|>final",
    "<channel|>final",
    "<|channel|>commentary",
    "<channel|>commentary",
    "<|meta_sep|>final",
    "<|meta_sep|>commentary",
    "<|final|>",
    "</analysis>",
    "</thinking>",
    "<|/thinking|>",
    "<|/reasoning|>",
    "<|/thought|>",
    "<|/think|>",
    "</think>",
)

# Structural tokens can appear if a chat template's control tokens are exposed
# through the content field. They are removed without changing the current
# reasoning/answer channel.
STRUCTURAL_MARKERS = (
    "<|im_start|>assistant",
    "<|im_sep|>",
    "<|im_end|>",
    "<|fim_suffix|>",
)

# Keep the original public constant for callers that import it.
THINK_MARKERS = ("<think>", "</think>")
_ALL_STREAM_MARKERS = tuple(sorted(
    (*THINKING_START_MARKERS, *THINKING_END_MARKERS, *STRUCTURAL_MARKERS),
    key=len,
    reverse=True,
))
_START_MARKERS = frozenset(THINKING_START_MARKERS)
_END_MARKERS = frozenset(THINKING_END_MARKERS)

# Some OpenAI-compatible servers expose reasoning in separate delta fields
# instead of embedding marker tokens in delta.content.
_REASONING_FIELDS = (
    "reasoning_content",
    "reasoning",
    "reasoning_details",
    "reasoning_summary",
    "reasoning_text",
    "thinking_content",
    "thinking",
    "analysis_content",
    "analysis",
    "thought",
)
_REASONING_CHANNELS = frozenset({"analysis", "reasoning", "justify", "confidence"})
_FINAL_CHANNELS = frozenset({"final", "commentary"})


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
    """Extract text from common string, text-part, or nested text payloads."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        for key in ("text", "content", "summary"):
            value = content.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, list):
                nested_text = content_to_text(value)
                if nested_text:
                    return nested_text
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = str(part.get("type") or "").lower()
            if (
                part_type in {"text", "output_text", "reasoning_text"}
                or part_type.startswith("reasoning.")
            ):
                value = part.get("text")
                if not isinstance(value, str):
                    value = part.get("summary")
                if isinstance(value, str):
                    parts.append(value)
        return "".join(parts)
    return ""


def split_stream_markers_with_reasoning(
    text: str,
    *,
    final: bool = False,
    in_think: bool = False,
) -> tuple[list[tuple[str, str]], str, bool]:
    """Split text into thinking and answer segments.

    Marker suffixes are carried between chunks so tokens split over native
    streaming boundaries are still recognized. Empty thinking sections are
    accepted and produce no empty segment. An unclosed thinking marker keeps
    the remainder classified as reasoning through the end of the stream.
    """
    segments: list[tuple[str, str]] = []
    current_kind = "thinking" if in_think else "content"
    current_text: list[str] = []
    index = 0

    def flush() -> None:
        if current_text:
            segments.append((current_kind, "".join(current_text)))
            current_text.clear()

    while index < len(text):
        marker = next(
            (item for item in _ALL_STREAM_MARKERS if text.startswith(item, index)),
            None,
        )
        if marker is not None:
            flush()
            if marker in _START_MARKERS:
                in_think = True
                current_kind = "thinking"
            elif marker in _END_MARKERS:
                in_think = False
                current_kind = "content"
            index += len(marker)
            continue

        remainder = text[index:]
        if not final and any(
            marker.startswith(remainder) for marker in _ALL_STREAM_MARKERS
        ):
            flush()
            return segments, remainder, in_think

        current_text.append(text[index])
        index += 1

    flush()
    return segments, "", in_think


def strip_stream_markers(
    text: str,
    final: bool = False,
    in_think: bool = False,
) -> tuple[str, str, bool]:
    """Return answer-only text, a partial marker suffix, and parser state."""
    segments, remainder, in_think = split_stream_markers_with_reasoning(
        text, final=final, in_think=in_think
    )
    visible = "".join(value for kind, value in segments if kind == "content")
    return visible, remainder, in_think


def strip_think_markers(text: str) -> str:
    """Remove complete reasoning segments and control markers from a response."""
    visible, _, _ = strip_stream_markers(text, final=True)
    return visible


def _reasoning_values(mapping: dict[str, Any]) -> list[str]:
    """Extract the first populated alias for explicit reasoning in a payload."""
    for field in _REASONING_FIELDS:
        value = content_to_text(mapping.get(field))
        if not value:
            continue
        # Some adapters wrap explicit reasoning fields in their own
        # delimiters. The field already tells us the text is private, so
        # remove the wrappers without changing its reasoning classification.
        for marker in _ALL_STREAM_MARKERS:
            value = value.replace(marker, "")
        if value:
            return [value]
    return []


def _channel_name(*mappings: dict[str, Any]) -> str:
    """Return a normalized explicit channel name, when supplied by a server."""
    for mapping in mappings:
        for key in ("channel", "role_channel"):
            value = mapping.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return ""


def _marked_segments(
    text: str,
    *,
    marker_carry: str,
    in_think: bool,
    final: bool = False,
) -> tuple[list[tuple[str, str]], str, bool]:
    """Process marker-bearing text while retaining state across stream chunks."""
    return split_stream_markers_with_reasoning(
        marker_carry + text,
        final=final,
        in_think=in_think,
    )


def iter_chat_stream_events(
    response: object,
    *,
    thinking_enabled: bool = True,
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield separate reasoning, answer, and usage events from a native stream.

    When Think is enabled, streamed content starts in the thinking channel
    immediately. No opening marker is required and no initial text is buffered.
    A recognized closing marker or final channel switches subsequent content
    to the answer channel. When Think is disabled, content starts in the answer
    channel; explicit reasoning markers and fields are still identified so
    callers can discard them safely.
    """
    response_dict = response_mapping(response)
    if response_dict:
        choices = response_dict.get("choices") or []
        if not choices:
            raise RuntimeError("The chat completion returned no choices.")
        choice = response_mapping(choices[0])
        message = response_mapping(choice.get("message"))

        explicit_reasoning = (
            _reasoning_values(message)
            or _reasoning_values(choice)
            or _reasoning_values(response_dict)
        )
        for reasoning_text in explicit_reasoning:
            yield "thinking", reasoning_text, {}

        channel = _channel_name(message, choice)
        text = content_to_text(message.get("content"))
        if not text:
            text = content_to_text(message.get("final"))
        if not text:
            text = content_to_text(message.get("answer"))
        if text:
            if channel in _REASONING_CHANNELS:
                yield "thinking", text, {}
            elif channel in _FINAL_CHANNELS:
                yield "content", text, {}
            else:
                segments, _, _ = split_stream_markers_with_reasoning(
                    text,
                    final=True,
                    in_think=thinking_enabled and not explicit_reasoning,
                )
                for kind, segment in segments:
                    if segment:
                        yield kind, segment, {}
        usage = response_mapping(response_dict.get("usage"))
        yield "usage", "", usage
        return

    if isinstance(response, (str, bytes)) or not hasattr(response, "__iter__"):
        raise RuntimeError(
            "Unexpected chat-completion result: expected a response dictionary "
            "or stream iterator, received "
            f"{type(response).__name__}."
        )

    marker_carry = ""
    # Think ON means the first generated token belongs to the thinking part.
    # This is intentional: many templates omit the opening marker entirely.
    in_think = thinking_enabled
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
            message = response_mapping(choice.get("message"))

            # Some servers expose reasoning outside content. These fields are
            # unambiguously private reasoning and can coexist with final
            # content in the same delta object.
            explicit_reasoning = (
                _reasoning_values(delta)
                or _reasoning_values(message)
                or _reasoning_values(choice)
                or _reasoning_values(chunk)
            )
            if explicit_reasoning:
                for reasoning_text in explicit_reasoning:
                    if reasoning_text:
                        received_text = True
                        yield "thinking", reasoning_text, {}
                # A separate reasoning field is already fully classified;
                # ordinary delta.content is the final answer in this API shape.
                marker_carry = ""
                in_think = False

            channel = _channel_name(delta, message, choice)
            piece = content_to_text(delta.get("content"))
            if not piece:
                piece = content_to_text(delta.get("final"))
            if not piece:
                piece = content_to_text(delta.get("answer"))
            if not piece:
                piece = content_to_text(message.get("content"))
            if not piece and isinstance(choice.get("text"), str):
                piece = choice["text"]

            if channel in _REASONING_CHANNELS:
                marker_carry = ""
                in_think = True
                if piece:
                    received_text = True
                    yield "thinking", piece, {}
                continue
            if channel in _FINAL_CHANNELS:
                marker_carry = ""
                in_think = False
                if piece:
                    received_text = True
                    yield "content", piece, {}
                continue
            if not piece:
                continue

            segments, marker_carry, in_think = _marked_segments(
                piece,
                marker_carry=marker_carry,
                in_think=in_think,
            )
            for kind, segment in segments:
                if segment:
                    received_text = True
                    yield kind, segment, {}

    if marker_carry:
        segments, _, in_think = split_stream_markers_with_reasoning(
            marker_carry,
            final=True,
            in_think=in_think,
        )
        for kind, segment in segments:
            if segment:
                received_text = True
                yield kind, segment, {}

    if not received_text:
        raise RuntimeError(
            "The chat-completion stream produced no assistant text. Check the "
            "model chat handler and llama-cpp-python version."
        )
    yield "usage", "", usage


def iter_chat_stream(
    response: object,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield answer-only deltas and final native usage for legacy callers.

    Reasoning events are intentionally omitted for query generation and other
    callers that should consume only the assistant's final answer.
    """
    response_is_mapping = bool(response_mapping(response))
    visible_content_received = False
    final_usage: dict[str, Any] = {}
    for kind, text, usage in iter_chat_stream_events(
        response, thinking_enabled=False
    ):
        if kind == "content" and text:
            visible_content_received = True
            yield text, {}
        elif kind == "usage":
            final_usage = usage

    if not response_is_mapping and not visible_content_received:
        raise RuntimeError(
            "The chat-completion stream produced no assistant text. Check the "
            "model chat handler and llama-cpp-python version."
        )
    yield "", final_usage
