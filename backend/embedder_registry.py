"""Embedder identity, GGUF metadata and per-embedder database layout."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from .model_fingerprint import get_model_fingerprint

MAX_KNOWLEDGE_MODEL_DISPLAY_NAME_LENGTH = 30
# Keep the existing public name as an alias for callers that import it.
MAX_EMBEDDER_DISPLAY_NAME_LENGTH = MAX_KNOWLEDGE_MODEL_DISPLAY_NAME_LENGTH
DEFAULT_EMBEDDING_CONFIG: dict[str, Any] = {
    "pooling_type": "mean",
    "normalization": "l2",
    "document_prefix": "Document: ",
    "query_prefix": "",
    "embedding_context": 2048,
    "embedding_batch_size": 2048,
    "embedding_micro_batch_size": 2048,
}


def normalize_embedding_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize only vector-affecting settings into a stable identity payload.

    GPU placement, CPU threads, and other runtime resource settings deliberately
    do not affect identity: they do not change the embedding values.
    """
    supplied = config or {}
    result = dict(DEFAULT_EMBEDDING_CONFIG)
    unknown = set(supplied) - set(DEFAULT_EMBEDDING_CONFIG)
    if unknown:
        raise ValueError(f"Unsupported embedding configuration keys: {', '.join(sorted(unknown))}")
    result.update(supplied)
    if result["pooling_type"] not in {"mean", "cls", "last"}:
        raise ValueError("Unsupported embedding pooling_type.")
    if result["normalization"] not in {"l2", "none"}:
        raise ValueError("Unsupported embedding normalization.")
    for key in ("document_prefix", "query_prefix"):
        if not isinstance(result[key], str) or len(result[key]) > 500:
            raise ValueError(f"{key} must be a string of at most 500 characters.")
    for key, low, high in (
        ("embedding_context", 256, 32768),
        ("embedding_batch_size", 1, 8192),
        ("embedding_micro_batch_size", 1, 8192),
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}.")
    return result


def knowledge_model_display_name(value: Any, model_path: str | Path) -> str:
    """Choose a GGUF metadata name or filename fallback, limited to 30 chars."""
    resolved_path = Path(model_path).expanduser()
    candidate = str(value).strip() if value is not None else ""
    if not candidate:
        candidate = resolved_path.stem
    # Whitespace is part of the 30-character limit; preserve internal spaces.
    return candidate[:MAX_KNOWLEDGE_MODEL_DISPLAY_NAME_LENGTH]


def _embedder_display_name(value: Any, model_path: Path) -> str:
    """Compatibility wrapper for the registered embedder naming path."""
    return knowledge_model_display_name(value, model_path)


def inspect_embedder_metadata(
    model_path: str | Path, *, cancel_check: Any = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Read only the GGUF header fields needed to identify an embedder.

    This deliberately avoids the full chat-model inspector, which also walks
    tensor descriptors and may be slow for multi-gigabyte expert models.
    """
    if callable(cancel_check):
        cancel_check()
    from .model.gguf_inspector import inspect_gguf_header_metadata

    resolved_path = Path(model_path).expanduser().resolve(strict=True)
    metadata = inspect_gguf_header_metadata(
        resolved_path, progress_callback=progress_callback,
    )
    if callable(cancel_check):
        cancel_check()
    model_name = _embedder_display_name(metadata.get("model_name_metadata"), resolved_path)
    return {
        "model_name": model_name,
        "embedding_length": metadata.get("embedding_length"),
        "architecture": metadata.get("architecture"),
        "quantization": metadata.get("quantization"),
        "metadata": metadata,
    }




def build_embedder_identity(
    model_path: str | Path,
    *,
    embedding_config: dict[str, Any] | None = None,
    model_metadata: dict[str, Any] | None = None,
    cancel_check: Any = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Build an embedder record from the 100 KiB file fingerprint and config.

    File size is stored separately and participates in the identity. Model
    files are never fully hashed during registration or loading.
    """
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".gguf":
        raise ValueError("The embedder must be an existing GGUF file.")

    if callable(cancel_check):
        cancel_check()
    config = normalize_embedding_config(embedding_config)
    fingerprint = get_model_fingerprint(path, cancel_check=cancel_check)
    if callable(progress_callback):
        progress_callback({"stage": "metadata_start", "percent": 0.0})
    metadata = model_metadata or inspect_embedder_metadata(
        path, cancel_check=cancel_check, progress_callback=progress_callback,
    )
    if callable(cancel_check):
        cancel_check()
    if callable(progress_callback):
        progress_callback({"stage": "metadata", "percent": 100.0})
    model_name = _embedder_display_name(
        metadata.get("model_name") or metadata.get("model_name_metadata"), path
    )

    if callable(cancel_check):
        cancel_check()
    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    config_sha256 = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    identity = hashlib.sha256(
        f"prefix-sha256:{fingerprint.prefix_sha256}:"
        f"file-size:{fingerprint.file_size}:config:{config_sha256}".encode("utf-8")
    ).hexdigest()
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name).strip(".-_").lower()[:64] or "embedder"
    dimension = metadata.get("embedding_length")
    try:
        dimension = int(dimension) if dimension is not None else None
    except (TypeError, ValueError):
        dimension = None
    metadata_payload = metadata.get("metadata") or {
        key: value for key, value in metadata.items() if key != "metadata"
    }
    return {
        "id": identity,
        "model_name": model_name,
        "model_path": str(path),
        "file_fingerprint": fingerprint.prefix_sha256,
        "file_size": fingerprint.file_size,
        "config_sha256": config_sha256,
        "config_json": config_json,
        "config": config,
        "metadata_json": json.dumps(
            metadata_payload, ensure_ascii=False, sort_keys=True, default=str
        ),
        "metadata_embedding_length": dimension,
        "database_name": f"{slug}-{identity[:16]}",
    }


__all__ = [
    "DEFAULT_EMBEDDING_CONFIG", "MAX_KNOWLEDGE_MODEL_DISPLAY_NAME_LENGTH",
    "MAX_EMBEDDER_DISPLAY_NAME_LENGTH", "knowledge_model_display_name",
    "normalize_embedding_config", "inspect_embedder_metadata", "build_embedder_identity",
]
