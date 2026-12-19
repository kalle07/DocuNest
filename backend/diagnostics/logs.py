"""Parse and format llama.cpp runtime diagnostics and parameter echoes."""

from __future__ import annotations

import ast
import re
from typing import Any

from ..config import KV_CACHE_TYPE_IDS, LAZY_MODE, TYPE_K, TYPE_V
from ..model_load_profiles import CHAT_LOAD_MODE_NAME

def extract_backend_events(log_text: str) -> list[str]:
    """Extract actual log messages and discard BackendEvent wrappers."""
    extracted_lines: list[str] = []

    for raw_line in log_text.splitlines():
        if "BackendEvent(" in raw_line:
            match = re.search(r"\bdata=(.*),\s*sequence=", raw_line)
            if not match:
                continue
            try:
                event_data = ast.literal_eval(match.group(1).strip())
            except (ValueError, SyntaxError):
                continue
            if isinstance(event_data, str):
                extracted_lines.extend(event_data.splitlines())
            continue
        extracted_lines.append(raw_line)

    return extracted_lines



_KV_TYPE_NAMES_BY_ID = {value: name for name, value in KV_CACHE_TYPE_IDS.items()}


def _parse_kv_cache_allocations(log_text: str) -> list[dict[str, Any]]:
    """Parse llama.cpp's effective KV-cache allocation summary lines.

    Current llama.cpp builds report the effective types as ``K (q8_0)`` and
    ``V (q8_0)`` rather than as ``type_k = q8_0`` / ``type_v = q8_0``.
    Preserve the complete source line so it can be shown in diagnostics.
    """
    pattern = re.compile(
        r"llama_kv_cache:\s*size\s*=\s*(?P<total>[\d.]+)\s*MiB"
        r"\s*\(\s*(?P<cells>\d+)\s*cells\s*,\s*"
        r"(?P<layers>\d+)\s*layers\s*,\s*"
        r"(?P<seqs>[\d/]+)\s*seqs?\s*\)\s*,\s*"
        r"K\s*\(\s*(?P<k_type>[A-Za-z0-9_]+)\s*\)\s*:\s*"
        r"(?P<k_mib>[\d.]+)\s*MiB\s*,\s*"
        r"V\s*\(\s*(?P<v_type>[A-Za-z0-9_]+)\s*\)\s*:\s*"
        r"(?P<v_mib>[\d.]+)\s*MiB",
        re.IGNORECASE,
    )
    allocations: list[dict[str, Any]] = []
    for line in log_text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        values = match.groupdict()
        allocations.append(
            {
                "total_mib": float(values["total"]),
                "cells": int(values["cells"]),
                "layers": int(values["layers"]),
                "sequences": values["seqs"],
                "type_k": values["k_type"].lower(),
                "k_mib": float(values["k_mib"]),
                "type_v": values["v_type"].lower(),
                "v_mib": float(values["v_mib"]),
                "source_line": line.strip(),
            }
        )
    return allocations


def _runtime_kv_type_echoes(
    log_text: str,
    parameter: str,
) -> list[tuple[str, str]]:
    """Find effective K/V types, including the compact cache-allocation form."""
    echoes = _runtime_setting_echoes(log_text, parameter)
    type_key = "type_k" if parameter == "type_k" else "type_v"
    for allocation in _parse_kv_cache_allocations(log_text):
        echoes.append((allocation[type_key], allocation["source_line"]))
    return echoes


def _runtime_setting_echoes(
    log_text: str,
    parameter: str,
) -> list[tuple[str, str]]:
    """Find every explicit echo of a parameter in the captured llama.cpp log.

    Keep the source line with each value. Returning every occurrence avoids a
    misleading result when an unrelated or earlier context reports a default
    such as ``inherit`` while the actual KV-cache initialization reports the
    configured type.
    """
    key_pattern = re.escape(parameter).replace("_", r"[_ ]")
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){key_pattern}\s*(?:=|:)\s*"
        rf"([A-Za-z0-9_.+/-]+)",
        re.IGNORECASE,
    )
    echoes: list[tuple[str, str]] = []
    for line in log_text.splitlines():
        for match in pattern.finditer(line):
            echoes.append((match.group(1), line.strip()))
    return echoes


def _normalise_runtime_value(parameter: str, value: str) -> str:
    """Normalize equivalent llama.cpp spellings before comparing values."""
    actual = value.strip().strip("\"'").lower()
    if parameter == "load_mode":
        actual = actual.removeprefix("llama_load_mode_")
        # Normalize enum names and native log spellings.
        return re.sub(r"[^a-z0-9]", "", actual)
    if parameter == "lazy_mode":
        actual = actual.removeprefix("llama_lazy_mode_")
        return re.sub(r"[^a-z0-9]", "", actual)
    if parameter in {"type_k", "type_v"}:
        actual = actual.removeprefix("ggml_type_")
        if actual.isdigit():
            return _KV_TYPE_NAMES_BY_ID.get(int(actual), actual).lower()
        return actual
    if parameter == "kv_unified":
        if actual in {"1", "yes", "on"}:
            return "true"
        if actual in {"0", "no", "off"}:
            return "false"
    return actual


def _enum_argument_description(
    value: Any,
    configured_name: str,
    enum_prefix: str,
) -> str:
    """Describe an enum argument without depending on its enum implementation."""
    enum_name = getattr(value, "name", None)
    enum_value = getattr(value, "value", value)
    display_name = enum_name or f"{enum_prefix}{configured_name}"
    return f"{display_name} (enum value={enum_value})"


def _kv_argument_description(value: Any) -> str:
    """Describe the integer GGML type ID passed to the Python binding."""
    try:
        type_id = int(value)
    except (TypeError, ValueError):
        return f"{value!r} (invalid; expected integer GGML type ID)"
    type_name = _KV_TYPE_NAMES_BY_ID.get(type_id)
    if type_name is None:
        return f"unknown GGML type ID {type_id}"
    return f"{type_name} (GGML type ID {type_id})"


def _runtime_echo_status(
    parameter: str,
    expected: Any,
    logged_value: str | None,
    *,
    configured_name: str | None = None,
) -> str:
    """Compare an optional llama.cpp log echo with the constructor argument."""
    if logged_value is None:
        return "not echoed in captured llama.cpp log"

    actual = _normalise_runtime_value(parameter, logged_value)
    if parameter in {"type_k", "type_v"}:
        try:
            expected_id = int(expected)
        except (TypeError, ValueError):
            return f"log echo={logged_value!r}; cannot validate invalid argument"
        expected_name = _KV_TYPE_NAMES_BY_ID.get(expected_id, "").lower()
        if actual in {expected_name, str(expected_id)}:
            return f"MATCH (runtime echoed {logged_value})"
        return f"MISMATCH (runtime echoed {logged_value})"

    if parameter == "kv_unified":
        if actual in {"true", "1", "yes", "on"}:
            actual_bool = True
        elif actual in {"false", "0", "no", "off"}:
            actual_bool = False
        else:
            return f"unrecognized runtime echo {logged_value!r}"
        return (
            f"MATCH (runtime echoed {logged_value})"
            if actual_bool is bool(expected)
            else f"MISMATCH (runtime echoed {logged_value})"
        )

    expected_labels = {_normalise_runtime_value(parameter, str(expected))}
    if configured_name:
        expected_labels.add(_normalise_runtime_value(parameter, configured_name))
    enum_name = getattr(expected, "name", None)
    enum_value = getattr(expected, "value", expected)
    if enum_name:
        expected_labels.add(_normalise_runtime_value(parameter, str(enum_name)))
    expected_labels.add(_normalise_runtime_value(parameter, str(enum_value)))
    return (
        f"MATCH (runtime echoed {logged_value})"
        if actual in expected_labels
        else f"MISMATCH (runtime echoed {logged_value})"
    )


def format_model_parameter_check(
    model_kwargs: dict[str, Any],
    log_text: str,
    *,
    log_source_label: str = "captured llama.cpp load log",
    include_matched_lines: bool = True,
) -> list[str]:
    """Format constructor arguments and any runtime echoes for load diagnostics.

    The first section reports values actually supplied in ``Llama(**kwargs)``.
    The second section reports independent llama.cpp log echoes when available.
    The caller supplies the complete captured log, regardless of whether raw
    log visibility is enabled. A missing echo is not treated as a failure.
    ``include_matched_lines`` only controls display, never the search itself.
    """
    # Runtime-selected cache types may differ from the module-level defaults.
    # Derive the expected labels from the exact integer IDs passed to Llama().
    dynamic_type_k = _KV_TYPE_NAMES_BY_ID.get(model_kwargs.get("type_k"), TYPE_K)
    dynamic_type_v = _KV_TYPE_NAMES_BY_ID.get(model_kwargs.get("type_v"), TYPE_V)
    settings = (
        ("load_mode", "load_mode", CHAT_LOAD_MODE_NAME, "enum", "LLAMA_LOAD_MODE_"),
        ("lazy_mode", "lazy_mode", LAZY_MODE, "enum", "LLAMA_LAZY_MODE_"),
        ("verbosity", "verbosity", None, "value", ""),
        ("kv_unified", "kv_unified", None, "bool", ""),
        ("type_k", "type_k", dynamic_type_k, "kv", ""),
        ("type_v", "type_v", dynamic_type_v, "kv", ""),
    )

    lines = [
        "",
        "[MODEL LOAD PARAMETER CHECK]",
        "Arguments supplied to llama_cpp.Llama():",
    ]
    for display_name, key, configured_name, kind, enum_prefix in settings:
        if key not in model_kwargs:
            lines.append(f"  {display_name}: NOT PASSED")
            continue
        value = model_kwargs[key]
        if kind == "enum":
            description = _enum_argument_description(
                value, configured_name, enum_prefix
            )
        elif kind == "kv":
            description = _kv_argument_description(value)
        else:
            description = repr(value)
        lines.append(f"  {display_name}: {description}  [PASSED]")

    lines.append(f"Runtime log echo (searched in {log_source_label}):")
    matched_log_lines: list[str] = []
    for display_name, key, configured_name, kind, _enum_prefix in settings:
        if key not in model_kwargs:
            continue

        echoes = (
            _runtime_kv_type_echoes(log_text, key)
            if key in {"type_k", "type_v"}
            else _runtime_setting_echoes(log_text, key)
        )
        if not echoes:
            status = f"not echoed in {log_source_label}"
        else:
            # For cache types, the cache-allocation line is authoritative.
            # Earlier context/configuration lines can legitimately say
            # "inherit" even when the initialized cache resolves to q8_0.
            authoritative_echoes = echoes
            uses_cache_init = False
            if key in {"type_k", "type_v"}:
                cache_init_echoes = [
                    item for item in echoes
                    if "llama_kv_cache" in item[1].lower()
                    or "kv cache" in item[1].lower()
                ]
                if cache_init_echoes:
                    authoritative_echoes = cache_init_echoes
                    uses_cache_init = True

            statuses = [
                _runtime_echo_status(
                    key,
                    model_kwargs[key],
                    value,
                    configured_name=configured_name,
                )
                for value, _source_line in authoritative_echoes
            ]
            distinct_values: dict[str, list[str]] = {}
            for value, _source_line in authoritative_echoes:
                canonical = _normalise_runtime_value(key, value)
                distinct_values.setdefault(canonical, [])
                if value not in distinct_values[canonical]:
                    distinct_values[canonical].append(value)
            if len(distinct_values) > 1:
                raw_values = [
                    repr(value)
                    for values in distinct_values.values()
                    for value in values
                ]
                status = (
                    "CONFLICT (authoritative runtime log lines contain: "
                    + ", ".join(raw_values)
                    + ")"
                )
            else:
                status = statuses[0]
                if uses_cache_init:
                    status += " [KV cache initialization]"

            # Retain every echo, including non-authoritative ones, so visible
            # diagnostics can explain why a generic value differs from the final one.
            for _value, source_line in echoes:
                if source_line not in matched_log_lines:
                    matched_log_lines.append(source_line)
        lines.append(f"  {display_name}: {status}")

    allocations = _parse_kv_cache_allocations(log_text)
    if allocations:
        lines.append("Effective KV cache allocation (llama_kv_cache):")
        for allocation in allocations:
            lines.append(
                "  "
                f"{allocation['total_mib']:,.2f} MiB total; "
                f"{allocation['cells']:,} cells; "
                f"{allocation['layers']} layers; "
                f"{allocation['sequences']} seqs; "
                f"K={allocation['type_k']} "
                f"({allocation['k_mib']:,.2f} MiB); "
                f"V={allocation['type_v']} "
                f"({allocation['v_mib']:,.2f} MiB)"
            )

    if include_matched_lines and matched_log_lines:
        lines.append("Matched runtime log lines:")
        lines.extend(f"  {line}" for line in matched_log_lines)

    lines.append(
        f"Note: runtime checks search the complete {log_source_label}. "
        "For type_k/type_v, an explicit KV-cache allocation record (K/V type) "
        "takes priority over generic context defaults. [PASSED] only confirms the "
        "value was supplied to the Python constructor."
    )
    return lines
