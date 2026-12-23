"""Scalar normalization and structural helpers for GGUF metadata."""

from __future__ import annotations

import re
from typing import Any, Iterator, Mapping


def _plain_value(value: Any) -> Any:
    """Convert parser/numpy-like scalar values into compact JSON-friendly data."""
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        try:
            return _plain_value(value.value)
        except Exception:
            pass
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value[:40]]
    if isinstance(value, Mapping):
        return {
            str(key): _plain_value(item)
            for key, item in list(value.items())[:64]
        }
    return str(value)

def _iter_metadata_items(
    metadata: Mapping[str, Any],
    prefix: str = "",
) -> Iterator[tuple[str, Any]]:
    """Yield dotted metadata keys while retaining raw values for counts."""
    for key, value in metadata.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            yield from _iter_metadata_items(value, full_key)
        else:
            yield full_key, value

def _flatten_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten metadata dictionaries and compact potentially huge values."""
    return {key: _plain_value(value) for key, value in _iter_metadata_items(metadata)}

def _first_value(
    metadata: Mapping[str, Any],
    predicates: tuple[str, ...],
) -> tuple[str | None, Any]:
    """Return the first metadata item whose normalized key contains a term."""
    for key, value in metadata.items():
        lowered = key.lower()
        if any(term in lowered for term in predicates):
            return key, value
    return None, None

def _as_int(value: Any) -> int | None:
    """Convert scalar metadata values to an integer without guessing."""
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        text = str(value).strip().replace(",", "")
        match = re.fullmatch(
            r"([0-9]+(?:\.[0-9]+)?)\s*([KMBT])?",
            text,
            re.IGNORECASE,
        )
        if not match:
            return None
        amount = float(match.group(1))
        suffix = (match.group(2) or "").upper()
        scale = {
            "": 1,
            "K": 1_000,
            "M": 1_000_000,
            "B": 1_000_000_000,
            "T": 1_000_000_000_000,
        }[suffix]
        return int(amount * scale)

def _sequence(value: Any) -> list[Any] | None:
    """Return a bounded sequence for small structural metadata arrays."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "tolist"):
        try:
            converted = value.tolist()
            return converted if isinstance(converted, list) else None
        except Exception:
            return None
    return None

def _is_enabled_metadata_value(value: Any) -> bool | None:
    """Return True/False for recognizable flags, or None when value is unknown."""
    plain = _plain_value(value)
    if isinstance(plain, bool):
        return plain
    if isinstance(plain, (int, float)):
        return plain > 0
    if isinstance(plain, str):
        normalized = plain.strip().lower()
        if normalized in {"true", "yes", "on", "enabled", "supported", "present", "1"}:
            return True
        if normalized in {"", "false", "no", "off", "0", "none", "disabled", "unsupported", "absent"}:
            return False
        return None
    if isinstance(plain, (list, tuple)):
        states = [_is_enabled_metadata_value(item) for item in plain]
        if any(state is True for state in states):
            return True
        if any(state is None for state in states):
            return None
        return False
    if isinstance(plain, Mapping):
        for key in ("enabled", "is_enabled", "supported", "present"):
            if key in plain:
                return _is_enabled_metadata_value(plain[key])
    return None

def _format_bytes(size: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(size)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:,.2f} {unit}"
        amount /= 1024
    return f"{amount:,.2f} TiB"

def _tensor_names(parser: Any) -> list[str]:
    """Read tensor names only, if this parser version exposes them."""
    names: list[str] = []
    for attribute in ("tensor_names", "tensor_names_list", "tensors"):
        tensor_data = getattr(parser, attribute, None)
        if isinstance(tensor_data, Mapping):
            candidates = tensor_data.keys()
        elif isinstance(tensor_data, (list, tuple, set)):
            candidates = tensor_data
        else:
            continue
        for candidate in candidates:
            name = str(getattr(candidate, "name", candidate))
            if name and name not in names:
                names.append(name)
    return names
