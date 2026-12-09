"""GGUF inspection and optional llama.cpp model initialization.

GGUF metadata inspection is intentionally importable without llama.cpp being
installed. Loader symbols are resolved lazily because the runtime dependency is
optional for metadata-only workflows and tests.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .gguf_inspector import (
    estimate_placement_for_context, inspect_gguf_header_metadata, inspect_gguf_model,
)

__all__ = [
    "build_model_kwargs",
    "estimate_placement_for_context",
    "inspect_gguf_model",
    "inspect_gguf_header_metadata",
    "load_model_with_diagnostics",
    "load_model_with_optional_mtp",
]

_LOADER_EXPORTS = {
    "build_model_kwargs",
    "load_model_with_diagnostics",
    "load_model_with_optional_mtp",
}


def __getattr__(name: str) -> Any:
    if name in _LOADER_EXPORTS:
        loader_module = import_module(".loader", __name__)
        return getattr(loader_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
