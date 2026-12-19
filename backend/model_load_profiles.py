"""Independent llama.cpp constructor loading profiles for each model role.

The profiles intentionally resolve the enum at the constructor boundary. This
keeps the chat model, embedder, and reranker independently configurable while
requiring the modern llama-cpp-python load-mode API.
"""

from __future__ import annotations

from typing import Any


CHAT_LOAD_MODE_NAME = "MMAP"
EMBEDDER_LOAD_MODE_NAME = "MMAP"
RERANKER_LOAD_MODE_NAME = "MMAP"


def _resolve_load_mode(llama_cpp_module: Any, *, role: str, mode_name: str) -> Any:
    """Resolve a named modern llama load-mode enum or raise a clear error."""
    namespace = getattr(llama_cpp_module, "llama_load_mode", None)
    enum_name = f"LLAMA_LOAD_MODE_{mode_name}"
    value = getattr(namespace, enum_name, None) if namespace is not None else None
    if value is None:
        try:
            from importlib.metadata import PackageNotFoundError, version

            try:
                installed_version = version("llama-cpp-python")
            except PackageNotFoundError:
                installed_version = "unknown"
        except Exception:  # pragma: no cover - defensive diagnostic fallback
            installed_version = "unknown"
        raise RuntimeError(
            f"The installed llama-cpp-python build (version {installed_version}) "
            f"does not expose llama_cpp.llama_load_mode.{enum_name}, required "
            f"for the {role} model. Update llama-cpp-python; deprecated "
            "use_mmap/use_mlock arguments are not used as a fallback."
        )
    return value


def build_chat_model_load_options(llama_cpp_module: Any) -> dict[str, Any]:
    """Return constructor options specific to the chat-model load profile."""
    return {
        "load_mode": _resolve_load_mode(
            llama_cpp_module, role="chat", mode_name=CHAT_LOAD_MODE_NAME
        )
    }


def build_embedder_load_options(llama_cpp_module: Any) -> dict[str, Any]:
    """Return constructor options specific to the embedding-model load profile."""
    return {
        "load_mode": _resolve_load_mode(
            llama_cpp_module, role="embedder", mode_name=EMBEDDER_LOAD_MODE_NAME
        )
    }


def build_reranker_load_options(llama_cpp_module: Any) -> dict[str, Any]:
    """Return constructor options specific to the reranker load profile."""
    return {
        "load_mode": _resolve_load_mode(
            llama_cpp_module, role="reranker", mode_name=RERANKER_LOAD_MODE_NAME
        )
    }
