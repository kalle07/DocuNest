"""Shared configuration and pure helpers for the knowledge subsystem."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
from typing import Any

from .storage.paths import APP_DATA_DIR
from .model_paths import PROJECT_ROOT

KNOWLEDGE_ROOT = APP_DATA_DIR / "knowledge"
SQLITE_PATH = KNOWLEDGE_ROOT / "metadata.sqlite"
LANCEDB_PATH = KNOWLEDGE_ROOT / "vectors.lancedb"
DEFAULT_EMBEDDER_NAME = "bge-m3.F16.gguf"
DEFAULT_RERANKER_NAME = "bge-reranker-v2-m3-FP16.gguf"
DEFAULT_RERANKER_CONTEXT = 2048
VECTOR_SEARCH_METRIC = "cosine"
DEFAULT_CHUNK_SIZE = 2000
DEFAULT_OVERLAP = 200
MAX_SNIPPET_SIZE = 5000
ANN_INDEX_MIN_ROWS = 1024
ANN_INDEX_MAX_PARTITIONS = 256
PARSER_VERSION = "pdf-converter-integrated-v1"
CHUNKER_VERSION = f"char-window-{DEFAULT_CHUNK_SIZE}-overlap-{DEFAULT_OVERLAP}-v1"
DEFAULT_PARSER_CONFIG = {
    "save_images": False,
    "save_drawings": False,
    "save_formulas": False,
    "detect_tables_with_lines": True,
    "detect_tables_without_lines": False,
    "enable_margin_check": True,
    "hyphen_fix_enabled": True,
    "include_metadata": True,
    "preserve_layout": False,
    "min_size_px": 100,
    "max_items_per_page": 10,
    "cores": 0,
}
class KnowledgeJobCancelled(Exception):
    """Raised when a user stops an ingestion job cooperatively."""


class KnowledgeRetrievalCancelled(Exception):
    """Raised when a user stops RAG retrieval before model generation."""


class KnowledgeDuplicateFilenameError(ValueError):
    """Raised when a different source uses a filename already present in a topic."""

    def __init__(self, conflicts: list[dict[str, Any]]) -> None:
        self.conflicts = conflicts
        names = ", ".join(sorted({str(item.get("file_name") or "file") for item in conflicts}))
        super().__init__(
            f"A file named {names} already exists in the destination topic. "
            "Choose whether to create a separate copy or overwrite the existing managed file."
        )


PARSER_BOOLEAN_OPTIONS = {
    "save_images", "save_drawings", "save_formulas", "detect_tables_with_lines",
    "detect_tables_without_lines", "enable_margin_check", "hyphen_fix_enabled",
    "include_metadata", "preserve_layout",
}


def _normalise_parser_config(payload: dict[str, Any] | None) -> tuple[dict[str, Any], int, str]:
    supplied = payload or {}
    config: dict[str, Any] = {}
    for key in PARSER_BOOLEAN_OPTIONS:
        value = supplied.get(key, DEFAULT_PARSER_CONFIG[key])
        config[key] = value if isinstance(value, bool) else DEFAULT_PARSER_CONFIG[key]
    for key, low, high in (("min_size_px", 10, 5000), ("max_items_per_page", 1, 100)):
        try:
            config[key] = max(low, min(high, int(supplied.get(key, DEFAULT_PARSER_CONFIG[key]))))
        except (TypeError, ValueError):
            config[key] = DEFAULT_PARSER_CONFIG[key]
    try:
        cores = max(0, min(64, int(supplied.get("cores", DEFAULT_PARSER_CONFIG["cores"]))))
    except (TypeError, ValueError):
        cores = DEFAULT_PARSER_CONFIG["cores"]
    fingerprint = hashlib.sha256(json.dumps(
        {"parser_version": PARSER_VERSION, "config": config}, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return config, cores, fingerprint


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stable_document_id(path: str) -> str:
    normalized = str(Path(path).resolve()).casefold()
    return uuid.uuid5(uuid.NAMESPACE_URL, normalized).hex


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_file_cancellable(path: Path, cancel_event: Any | None = None) -> str:
    """Hash a file in bounded blocks and stop between reads when requested."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise KnowledgeJobCancelled("Ingestion stopped during source-file hashing.")
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    if cancel_event is not None and cancel_event.is_set():
        raise KnowledgeJobCancelled("Ingestion stopped during source-file hashing.")
    return digest.hexdigest()


def _iter_chunks(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP):
    """Yield the add-on's original character-window chunks without a full list."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    step = size - overlap
    # Preserve the original add-on's exact chunk boundaries, including any
    # leading/trailing whitespace in the source TXT.
    for start in range(0, len(text), step):
        yield start, text[start:start + size]


def _chunks(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """Compatibility helper for tests and small inputs."""
    return [chunk for _, chunk in _iter_chunks(text, size, overlap)]


def _normalise_vector(raw: Any, *, normalize: bool = True) -> list[float]:
    """Extract one embedding and optionally L2-normalize it."""
    import numpy as np

    if isinstance(raw, dict):
        for key in ("embedding", "embeddings", "data", "vector"):
            if key in raw:
                return _normalise_vector(raw[key], normalize=normalize)
        for value in raw.values():
            try:
                return _normalise_vector(value, normalize=normalize)
            except (TypeError, ValueError):
                continue
        raise ValueError("Embedding response did not contain a vector.")
    array = np.asarray(raw, dtype=np.float32)
    if array.ndim == 2:
        if array.shape[0] == 1:
            array = array[0]
        else:
            array = array.mean(axis=0)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"Unexpected embedding shape: {array.shape!r}")
    if normalize:
        norm = float(np.linalg.norm(array))
        if norm > 0:
            array = array / norm
    return array.astype(np.float32, copy=False).tolist()



__all__ = [
    "PROJECT_ROOT", "KNOWLEDGE_ROOT", "SQLITE_PATH", "LANCEDB_PATH",
    "DEFAULT_EMBEDDER_NAME", "DEFAULT_RERANKER_NAME", "DEFAULT_RERANKER_CONTEXT",
    "VECTOR_SEARCH_METRIC", "DEFAULT_CHUNK_SIZE",
    "DEFAULT_OVERLAP", "MAX_SNIPPET_SIZE", "ANN_INDEX_MIN_ROWS", "ANN_INDEX_MAX_PARTITIONS",
    "PARSER_VERSION", "CHUNKER_VERSION", "DEFAULT_PARSER_CONFIG",
    "KnowledgeJobCancelled", "KnowledgeRetrievalCancelled", "KnowledgeDuplicateFilenameError",
    "PARSER_BOOLEAN_OPTIONS", "_normalise_parser_config", "_now",
    "_stable_document_id", "_sha256_file", "_iter_chunks", "_chunks",
    "_normalise_vector",
]
