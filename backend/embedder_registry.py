"""Embedder identity, GGUF metadata and per-embedder database layout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable

from .knowledge_common import _sha256_file
from .storage.paths import APP_DATA_DIR


MAX_EMBEDDER_DISPLAY_NAME_LENGTH = 40
_SHA_CACHE_PATH = APP_DATA_DIR / "knowledge" / "embedder_sha256_cache.json"
_SHA_CACHE_LOCK = threading.RLock()


DEFAULT_EMBEDDING_CONFIG: dict[str, Any] = {
    "pooling_type": "mean",
    "normalization": "l2",
    "document_prefix": "Document: ",
    "query_prefix": "",
    "embedding_context": 4096,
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


def _embedder_display_name(value: Any, model_path: Path) -> str:
    """Choose a metadata name or filename fallback, limited to 40 characters."""
    candidate = str(value).strip() if value is not None else ""
    if not candidate:
        candidate = model_path.stem
    # Whitespace is part of the 40-character limit; preserve internal spaces.
    return candidate[:MAX_EMBEDDER_DISPLAY_NAME_LENGTH]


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



def cached_embedder_sha256(
    model_path: str | Path,
    *,
    cancel_check: Any = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Return the GGUF SHA-256, reusing it while name, size and mtime are unchanged.

    This intentionally follows the requested fast-cache policy: replacing a GGUF
    with different bytes while preserving its exact filename, byte size and
    modification timestamp will not be detected until those file attributes
    change or the cache file is removed.
    """
    if callable(cancel_check):
        cancel_check()
    path = Path(model_path).expanduser().resolve(strict=True)
    stat = path.stat()
    cache_key = str(path).casefold()
    signature = {
        "name": path.name,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    with _SHA_CACHE_LOCK:
        cache: dict[str, Any] = {}
        try:
            loaded = json.loads(_SHA_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache = loaded
        except (OSError, json.JSONDecodeError):
            pass
        cached = cache.get(cache_key)
        if isinstance(cached, dict) and all(cached.get(key) == value for key, value in signature.items()):
            digest = str(cached.get("sha256") or "")
            if len(digest) == 64:
                if callable(cancel_check):
                    cancel_check()
                if callable(progress_callback):
                    progress_callback({
                        "stage": "sha256_cached",
                        "bytes_processed": int(stat.st_size),
                        "total_bytes": int(stat.st_size),
                        "percent": 100.0,
                        "cached": True,
                    })
                return digest

        total_bytes = int(stat.st_size)
        if not callable(progress_callback) and not callable(cancel_check):
            digest = _sha256_file(path)
        else:
            bytes_processed = 0
            progress_interval = 16 * 1024 * 1024
            next_progress_at = progress_interval
            digest_builder = hashlib.sha256()
            if callable(progress_callback):
                progress_callback({
                    "stage": "sha256",
                    "bytes_processed": 0,
                    "total_bytes": total_bytes,
                    "percent": 0.0 if total_bytes else 100.0,
                    "cached": False,
                })
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    if callable(cancel_check):
                        cancel_check()
                    digest_builder.update(block)
                    bytes_processed += len(block)
                    if callable(progress_callback) and bytes_processed >= next_progress_at:
                        progress_callback({
                            "stage": "sha256",
                            "bytes_processed": bytes_processed,
                            "total_bytes": total_bytes,
                            "percent": min(100.0, bytes_processed * 100.0 / max(total_bytes, 1)),
                            "cached": False,
                        })
                        next_progress_at = bytes_processed + progress_interval
            if callable(cancel_check):
                cancel_check()
            digest = digest_builder.hexdigest()
        if callable(progress_callback):
            progress_callback({
                "stage": "sha256",
                "bytes_processed": total_bytes,
                "total_bytes": total_bytes,
                "percent": 100.0,
                "cached": False,
            })
        cache[cache_key] = {**signature, "sha256": digest}
        try:
            _SHA_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            temporary = _SHA_CACHE_PATH.with_name(f"{_SHA_CACHE_PATH.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, _SHA_CACHE_PATH)
        except OSError as exc:
            # The cache is only an optimization. A failed cache write must
            # never turn a valid, fully calculated digest into a failed
            # registration; expose the warning through operation status.
            if callable(progress_callback):
                progress_callback({
                    "stage": "sha256_cache_warning",
                    "bytes_processed": total_bytes,
                    "total_bytes": total_bytes,
                    "percent": 100.0,
                    "cached": False,
                    "warning": str(exc)[:240],
                })
        return digest


def build_embedder_identity(
    model_path: str | Path,
    *,
    embedding_config: dict[str, Any] | None = None,
    model_metadata: dict[str, Any] | None = None,
    cancel_check: Any = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Build a content- and configuration-addressed embedder record."""
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".gguf":
        raise ValueError("The embedder must be an existing GGUF file.")

    if callable(cancel_check):
        cancel_check()
    config = normalize_embedding_config(embedding_config)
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

    file_sha256 = cached_embedder_sha256(
        path, cancel_check=cancel_check, progress_callback=progress_callback
    )
    if callable(cancel_check):
        cancel_check()
    config_json = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    config_sha256 = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    identity = hashlib.sha256(f"{file_sha256}:{config_sha256}".encode("ascii")).hexdigest()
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
        "file_sha256": file_sha256,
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
    "DEFAULT_EMBEDDING_CONFIG", "MAX_EMBEDDER_DISPLAY_NAME_LENGTH",
    "normalize_embedding_config", "inspect_embedder_metadata", "cached_embedder_sha256", "build_embedder_identity",
]
