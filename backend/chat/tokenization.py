"""Native GGUF-template token counting and generation-budget helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .templates import _render_native_chat_template

if TYPE_CHECKING:
    from llama_cpp import Llama


def build_reasoning_options(
    supported_parameters: set[str],
    enable_thinking: bool,
) -> dict[str, object]:
    """Build native reasoning arguments afresh for every generation request."""
    if "reasoning_budget" not in supported_parameters:
        return {}

    candidates: dict[str, object] = {
        "reasoning_budget": -1 if enable_thinking else 0,
        "reasoning_start": "<think>",
        "reasoning_end": "</think>",
        "reasoning_start_in_prompt": True,
    }
    return {
        name: value
        for name, value in candidates.items()
        if name in supported_parameters
    }


def count_tokens(model: Llama, text: str, add_bos: bool = False) -> int:
    """Count text with the loaded model tokenizer."""
    return len(
        model.tokenize(
            text.encode("utf-8"),
            add_bos=add_bos,
            special=True,
        )
    )


def count_chat_prompt_tokens(
    model: Llama,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning_prefix: str | None = None,
) -> int:
    """Count the native GGUF-template prompt using llama.cpp and its tokenizer.

    llama_chat_apply_template receives role/content messages. It cannot accept
    OpenAI tool schemas or assistant tool-call objects. Those requests are
    handled by llama.cpp's normal generation path instead of being assigned a
    fabricated pre-generation token count.
    """
    if tools or tool_choice not in (None, "auto") or parallel_tool_calls is not None:
        raise RuntimeError(
            "Exact pre-generation budgeting for OpenAI tool schemas is not "
            "available through llama.cpp's native chat-template C API. "
            "Tool-enabled API requests must be governed by llama.cpp's native "
            "context handling; no approximate token count is used."
        )
    if any(message.get("tool_calls") or message.get("function_call") for message in messages):
        raise RuntimeError(
            "Exact pre-generation budgeting for assistant tool-call history is "
            "not available through llama.cpp's native role/content template API. "
            "No approximate token count is used."
        )

    metadata = getattr(model, "metadata", None)
    template = metadata.get("tokenizer.chat_template") if isinstance(metadata, dict) else None
    if not isinstance(template, str) or not template.strip():
        raise RuntimeError("The loaded model has no accessible embedded chat template.")

    try:
        rendered = _render_native_chat_template(
            template, messages, add_generation_prompt=True
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not render the loaded GGUF chat template through llama.cpp: {exc}"
        ) from exc
    if reasoning_prefix:
        rendered += reasoning_prefix
    return count_tokens(model, rendered, add_bos=False)


def fit_generation_tokens(
    context_size: int,
    prompt_tokens: int,
    requested_tokens: int,
) -> int:
    """Fit generation into the remaining context without altering messages."""
    if context_size <= 0:
        raise ValueError("The active model context size is unavailable.")
    available = int(context_size) - int(prompt_tokens)
    if available <= 0:
        raise ValueError(
            f"The complete conversation requires {prompt_tokens:,} prompt tokens, "
            f"but the model context is {context_size:,}. No output space remains. "
            "The conversation was not shortened or modified."
        )
    return min(max(1, int(requested_tokens)), available)
