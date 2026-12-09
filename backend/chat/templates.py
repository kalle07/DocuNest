"""GGUF chat-template inspection, validation and system-prompt composition."""

from __future__ import annotations

import ast
import ctypes
import importlib
import inspect
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llama_cpp import Llama

DOCUMENTS_ONLY_SYSTEM_PROMPT = (
    "You are an assistant who looks for attachments and sources to fulfill the user's request "
    "in the target language. If no sources are available, or if the available sources are not "
    "relevant to the topic or the inquiry, do not rely on your internal knowledge; instead, "
    "briefly explain why it is not possible to provide an appropriate answer."
)

DOCUMENTS_APPEND_SYSTEM_PROMPT = (
    "You are an assistant who looks for attachments and sources to fulfill the user's request "
    "in the target language. If no sources are available, or if the available sources are not "
    "relevant to the topic or the inquiry, do not rely on your own knowledge; instead, "
    "briefly explain why it is not possible to provide an appropriate answer."
)

LANGUAGE_INSTRUCTION = (
    "Detect the language of the user's last message using the ISO 639-1 language code "
    "(e.g., EN, ES, FR, DE, JA, ZH, AR, HI, ...).\n"
    "Respond ONLY in that detected language. Never switch languages mid-response."
)

_SYSTEM_PROMPT_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![a-z0-9_])(?:system[\s_-]*prompt|systemprompt)(?![a-z0-9_])[\"\']?\s*(?:=|:)"
)

_JINJA_BLOCK_RE = re.compile(r"{%[-+]?(.*?)[-+]?%}", re.DOTALL)

_JINJA_COMMENT_RE = re.compile(r"{#.*?#}", re.DOTALL)


def build_effective_system_prompt(
    base_prompt: str,
    include_documents: bool,
    *,
    include_language_instruction: bool = True,
) -> str:
    """Compose the optional Knowledge instruction and language policy.

    Browser-chat defaults include the language policy even when no literal
    template prompt was found. The external OpenAI-compatible API can disable
    this app-specific policy to preserve the external client's own messages.
    A per-chat user override bypasses this composer entirely.
    """
    base = str(base_prompt or "").strip()
    if include_documents:
        instruction = (
            DOCUMENTS_APPEND_SYSTEM_PROMPT if base
            else DOCUMENTS_ONLY_SYSTEM_PROMPT
        )
        if instruction not in base:
            base = f"{base}\n\n{instruction}" if base else instruction
    if include_language_instruction and LANGUAGE_INSTRUCTION not in base:
        base = f"{base}\n\n{LANGUAGE_INSTRUCTION}" if base else LANGUAGE_INSTRUCTION
    return base


def build_messages(
    user_input: str,
    enable_thinking: bool,
    system_prompt: str = "",
) -> list[dict[str, str]]:
    """Build messages with only the explicitly configured system prompt.

    Thinking is controlled by llama.cpp's native reasoning_budget option; no
    hidden formatting or assistant-role prompt is injected when the field is empty.
    """
    del enable_thinking  # Native reasoning_budget is applied at generation time.
    return [
        {"role": "system", "content": system_prompt.strip()},
        {"role": "user", "content": user_input},
    ]


def _read_quoted_template_value(source: str, position: int) -> str:
    """Read and decode one quoted string beginning at ``position``."""
    while position < len(source) and source[position].isspace():
        position += 1
    if position >= len(source) or source[position] not in {"'", '"'}:
        return ""

    quote = source[position]
    quote_width = 3 if source.startswith(quote * 3, position) else 1
    delimiter = quote * quote_width
    start = position
    position += quote_width
    value_start = position

    while position < len(source):
        if source[position] == "\\":
            position += 2
            continue
        if source.startswith(delimiter, position):
            literal = source[start:position + quote_width]
            try:
                value = ast.literal_eval(literal)
            except (SyntaxError, ValueError):
                value = source[value_start:position]
            return value.strip() if isinstance(value, str) else ""
        position += 1
    return ""


def _extract_named_system_prompt(template: str) -> str:
    """Extract a literal assigned to one of the supported system-prompt names."""
    source = _JINJA_COMMENT_RE.sub("", template)
    for match in _SYSTEM_PROMPT_ASSIGNMENT_RE.finditer(source):
        value = _read_quoted_template_value(source, match.end())
        if value:
            return value
    return ""


def _extract_system_role_else_prompt(template: str) -> str:
    """Extract static text from an ``else`` for a system-role conditional.

    This is deliberately conservative: dynamic Jinja expressions in the branch
    make its contents unsuitable for copying into an editable system prompt.
    """
    source = _JINJA_COMMENT_RE.sub("", template)
    tokens = list(_JINJA_BLOCK_RE.finditer(source))
    block_openers = {
        "if", "for", "macro", "block", "filter", "call", "with", "autoescape", "raw"
    }

    for index, token in enumerate(tokens):
        statement = token.group(1).strip()
        if not statement.startswith("if "):
            continue
        condition = statement[3:].lower()
        if "system" not in condition or "role" not in condition:
            continue

        depth = 1
        else_token = None
        closing_token = None
        for nested in tokens[index + 1:]:
            nested_statement = nested.group(1).strip()
            command = (
                nested_statement.split(None, 1)[0].rstrip("%-+")
                if nested_statement else ""
            )
            if command in block_openers:
                depth += 1
            elif command.startswith("end"):
                depth -= 1
                if depth == 0:
                    closing_token = nested
                    break
            elif command == "else" and depth == 1 and else_token is None:
                else_token = nested

        if else_token is None or closing_token is None:
            continue

        branch = source[else_token.end():closing_token.start()]
        # A dynamic expression can contribute meaningful prompt text. Never
        # guess by silently dropping it and copying only the remaining words.
        if "{{" in branch or "}}" in branch:
            continue
        branch = _JINJA_BLOCK_RE.sub("", branch)
        branch = re.sub(r"\s+", " ", branch).strip()
        if len(branch) >= 15 and len(branch.split()) >= 3:
            return branch
    return ""


def extract_system_prompt_from_template(template: object) -> str:
    """Extract a likely literal default system prompt from a GGUF Jinja template.

    Supports ``system_prompt``, ``system-prompt``, ``system prompt``, and
    ``systemprompt`` assignments. If none is present, checks a static ``else``
    branch paired with a conditional that tests a system message role. Returns
    an empty string when no safe literal candidate can be identified.
    """
    if not isinstance(template, str) or not template.strip():
        return ""
    return (
        _extract_named_system_prompt(template)
        or _extract_system_role_else_prompt(template)
    )


def _native_chat_template_api() -> tuple[Any, type]:
    """Return llama.cpp's native C chat-template function and message struct.

    llama-cpp-python does not expose ``Llama.apply_chat_template()`` as a
    public Llama method. The supported rendering API is the low-level
    ``llama_chat_apply_template`` function exported by its generated bindings.
    """
    try:
        bindings = importlib.import_module("llama_cpp.llama_cpp")
    except Exception as exc:
        raise RuntimeError(
            "The installed llama-cpp-python package does not expose its native "
            "llama_cpp.llama_cpp bindings module."
        ) from exc

    apply_template = getattr(bindings, "llama_chat_apply_template", None)
    message_type = getattr(bindings, "llama_chat_message", None)
    if not callable(apply_template) or not isinstance(message_type, type):
        raise RuntimeError(
            "The installed llama-cpp-python bindings do not expose the native "
            "llama_chat_apply_template C API and llama_chat_message structure. "
            "Exact GGUF template rendering is unavailable in this build."
        )
    return apply_template, message_type


def _render_native_chat_template(
    template: str,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Render messages through llama.cpp's own native chat-template API."""
    apply_template, message_type = _native_chat_template_api()
    native_messages = []
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not role:
            raise ValueError(f"messages[{index}].role must be a non-empty string.")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError(
                f"messages[{index}].content must be text for native template rendering."
            )
        if message.get("tool_calls") or message.get("function_call"):
            raise RuntimeError(
                "The native llama_chat_apply_template C API accepts role/content "
                "messages only; it cannot render assistant tool-call metadata."
            )
        native_messages.append(
            message_type(role=role.encode("utf-8"), content=content.encode("utf-8"))
        )

    if not native_messages:
        raise ValueError("At least one chat message is required for template rendering.")

    message_array_type = message_type * len(native_messages)
    message_array = message_array_type(*native_messages)
    template_bytes = template.encode("utf-8")
    # Allocate from input size so ordinary long conversations render in one
    # pass. If llama.cpp reports a larger required size, resize and retry.
    capacity = max(
        4096,
        len(template_bytes) * 2
        + sum(
            len(message.get("role", "").encode("utf-8"))
            + len((message.get("content") or "").encode("utf-8"))
            for message in messages
        ) * 4
        + 4096,
    )
    while True:
        output = ctypes.create_string_buffer(capacity)
        rendered_length = apply_template(
            template_bytes,
            message_array,
            len(native_messages),
            bool(add_generation_prompt),
            output,
            capacity,
        )
        rendered_length = int(rendered_length)
        if rendered_length < 0:
            raise RuntimeError(
                f"llama_chat_apply_template failed with native error {rendered_length}."
            )
        if rendered_length >= capacity:
            capacity = rendered_length + 1
            continue
        try:
            return bytes(output.raw[:rendered_length]).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(
                "llama_chat_apply_template returned invalid UTF-8 output."
            ) from exc


def validate_embedded_chat_template(model: Llama) -> set[str]:
    """Validate GGUF template rendering through llama.cpp's native C API."""
    metadata = getattr(model, "metadata", None)
    if not isinstance(metadata, dict):
        raise RuntimeError(
            "This llama-cpp-python build does not expose GGUF metadata. "
            "An embedded tokenizer.chat_template is required; no fallback is allowed."
        )

    template = metadata.get("tokenizer.chat_template")
    if not isinstance(template, str) or not template.strip():
        raise RuntimeError(
            "The GGUF does not contain an accessible tokenizer.chat_template. "
            "This application requires the embedded template and will not use "
            "a hardcoded or default chat format."
        )

    try:
        validation_prompt = _render_native_chat_template(
            template,
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": "Context-budget validation."},
            ],
            add_generation_prompt=True,
        )
        if not isinstance(validation_prompt, str):
            raise TypeError("The native template renderer did not return text.")
        model.tokenize(validation_prompt.encode("utf-8"), add_bos=False, special=True)
    except Exception as exc:
        raise RuntimeError(
            "The embedded GGUF chat template cannot be rendered and tokenized "
            f"through llama.cpp's native API: {type(exc).__name__}: {exc}"
        ) from exc

    print("Chat template: GGUF embedded tokenizer.chat_template")
    print("Template application: llama.cpp native llama_chat_apply_template C API")
    print("Context budgeting: native template rendering + loaded model tokenizer")

    try:
        parameters = set(inspect.signature(model.create_chat_completion).parameters)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Cannot inspect create_chat_completion(); generation controls "
            "cannot be verified."
        ) from exc

    if "reasoning_budget" in parameters:
        print(
            "Thinking control: native reasoning_budget "
            "(0 = OFF, -1 = unlimited); applied to every generation request."
        )
    else:
        print(
            "Thinking control: unavailable; this binding does not expose "
            "reasoning_budget."
        )
    return parameters
