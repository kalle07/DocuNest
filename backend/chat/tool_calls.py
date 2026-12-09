"""Translate Qwen XML-style tool-call text into OpenAI tool-call objects.

The external client remains responsible for executing the returned function.
This module only adapts the model's textual representation to the API schema.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from typing import Any

_TOOL_BLOCK_RE = re.compile(
    r"<tool_call\b[^>]*>(.*?)</tool_call\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_FUNCTION_EQUALS_RE = re.compile(
    r"<function\s*=\s*([^\s>]+)\s*>", flags=re.IGNORECASE
)
_FUNCTION_TAG_RE = re.compile(
    r"<function\s*>(.*?)</function\s*>", flags=re.IGNORECASE | re.DOTALL
)
_PARAMETER_EQUALS_RE = re.compile(
    r"<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_PARAMETER_TAG_RE = re.compile(
    r"<parameter\s*>(.*?)</parameter\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)


def _tool_specs(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Index declared OpenAI function tools by their exact function name."""
    result: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name:
            result[name] = function
    return result


def _allowed_names(
    tool_specs: dict[str, dict[str, Any]], tool_choice: str | dict[str, Any] | None
) -> set[str]:
    """Respect OpenAI's none and named-function tool-choice forms."""
    if tool_choice == "none":
        return set()
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str):
            return {name} if name in tool_specs else set()
    return set(tool_specs)


def _convert_parameter(value: str, schema: dict[str, Any]) -> Any:
    """Convert textual parameter data using its declared JSON Schema type."""
    value = html.unescape(value).strip()
    value_type = schema.get("type")
    if isinstance(value_type, list):
        value_type = next((item for item in value_type if item != "null"), None)

    if value_type == "string":
        return value
    if value_type == "integer":
        return int(value)
    if value_type == "number":
        return float(value)
    if value_type == "boolean":
        lowered = value.lower()
        if lowered not in {"true", "false"}:
            raise ValueError("Boolean tool parameters must be true or false.")
        return lowered == "true"
    if value_type in {"array", "object"}:
        parsed = json.loads(value)
        if value_type == "array" and not isinstance(parsed, list):
            raise ValueError("Expected an array tool parameter.")
        if value_type == "object" and not isinstance(parsed, dict):
            raise ValueError("Expected an object tool parameter.")
        return parsed

    # Preserve ordinary text, but accept already-serialized JSON literals.
    if value and value[0] in '{["' or value in {"true", "false", "null"}:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def _parse_json_tool_block(
    block: str,
    allowed: set[str],
) -> tuple[str, dict[str, Any]] | None:
    """Read a JSON-formatted tool block when a template emits that variant."""
    try:
        value = json.loads(block.strip())
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None

    function = value.get("function")
    name = value.get("name")
    arguments = value.get("arguments", value.get("parameters", {}))
    if isinstance(function, dict):
        name = function.get("name", name)
        arguments = function.get("arguments", arguments)
    if name not in allowed:
        return None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    return name, arguments


def _parse_qwen_function_block(
    block: str,
    allowed: set[str],
    tool_specs: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]] | None:
    """Read Qwen's ``<function=...><parameter=...>...`` representation."""
    function_match = _FUNCTION_EQUALS_RE.search(block)
    if function_match:
        name = function_match.group(1).strip().strip("\"'")
    else:
        function_match = _FUNCTION_TAG_RE.search(block)
        if not function_match:
            return None
        name = function_match.group(1).strip()
    if name not in allowed:
        return None

    function_schema = tool_specs[name]
    parameters_schema = function_schema.get("parameters")
    properties = (
        parameters_schema.get("properties", {})
        if isinstance(parameters_schema, dict) else {}
    )
    if not isinstance(properties, dict):
        properties = {}

    raw_parameters: list[tuple[str, str]] = []
    raw_parameters.extend(_PARAMETER_EQUALS_RE.findall(block))
    if not raw_parameters:
        raw_parameters.extend(_PARAMETER_TAG_RE.findall(block))
    arguments: dict[str, Any] = {}
    for parameter_name, raw_value in raw_parameters:
        parameter_name = parameter_name.strip().strip("\"'")
        schema = properties.get(parameter_name, {})
        if not isinstance(schema, dict):
            schema = {}
        arguments[parameter_name] = _convert_parameter(raw_value, schema)

    if isinstance(parameters_schema, dict):
        required = parameters_schema.get("required", [])
        if isinstance(required, list) and any(key not in arguments for key in required):
            return None
    return name, arguments


def parse_qwen_tool_calls(
    content: str,
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert declared Qwen XML-style tool calls to OpenAI response objects.

    Unrecognized or undeclared calls are left untouched as assistant text. This
    prevents the backend from fabricating calls to functions the client did not
    offer in the request.
    """
    specs = _tool_specs(tools)
    allowed = _allowed_names(specs, tool_choice)
    if not content or not allowed or "<tool_call" not in content.lower():
        return content, []

    calls: list[dict[str, Any]] = []
    max_calls = 1 if parallel_tool_calls is False else None

    def replace_match(match: re.Match[str]) -> str:
        if max_calls is not None and len(calls) >= max_calls:
            return match.group(0)
        block = match.group(1)
        try:
            parsed = _parse_json_tool_block(block, allowed)
            if parsed is None:
                parsed = _parse_qwen_function_block(block, allowed, specs)
        except (TypeError, ValueError, json.JSONDecodeError):
            return match.group(0)
        if parsed is None:
            return match.group(0)
        name, arguments = parsed
        calls.append({
            "id": f"call_{uuid.uuid4().hex}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
            },
        })
        return ""

    cleaned = _TOOL_BLOCK_RE.sub(replace_match, content).strip()
    return cleaned, calls
