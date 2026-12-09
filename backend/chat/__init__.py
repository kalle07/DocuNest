"""Chat utilities grouped by template, tokenization, formatting and tools."""

from .templates import (
    DOCUMENTS_ONLY_SYSTEM_PROMPT, DOCUMENTS_APPEND_SYSTEM_PROMPT, LANGUAGE_INSTRUCTION,
    build_effective_system_prompt, build_messages, extract_system_prompt_from_template,
    validate_embedded_chat_template,
)
from .tokenization import (
    build_reasoning_options, count_tokens, count_chat_prompt_tokens, fit_generation_tokens,
)
from .formatting import (
    THINK_MARKERS, response_mapping, content_to_text, strip_stream_markers,
    strip_think_markers, iter_chat_stream,
)
from .tool_calls import parse_qwen_tool_calls

__all__ = [
    "DOCUMENTS_ONLY_SYSTEM_PROMPT", "DOCUMENTS_APPEND_SYSTEM_PROMPT", "LANGUAGE_INSTRUCTION",
    "build_effective_system_prompt", "build_messages", "extract_system_prompt_from_template",
    "validate_embedded_chat_template", "build_reasoning_options", "count_tokens",
    "count_chat_prompt_tokens", "fit_generation_tokens", "THINK_MARKERS",
    "response_mapping", "content_to_text", "strip_stream_markers",
    "strip_think_markers", "iter_chat_stream", "parse_qwen_tool_calls",
]
