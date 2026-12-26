"""Shared configuration and pure helpers for the knowledge subsystem."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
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
CHUNKER_VERSION = f"sentence-window-{DEFAULT_CHUNK_SIZE}-word-overlap-{DEFAULT_OVERLAP}-v2"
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


_SENTENCE_END_RE = re.compile(
    r"[.!?…]+[\"'’”»)\]}]*(?=\s|$)|[。！？]+[\"'’”»)\]}]*(?=\s|$)"
)
_PARAGRAPH_END_RE = re.compile(r"\n[\t ]*\n+")
_NON_TERMINAL_ABBREVIATIONS = {
    "approx", "bzw", "ca", "capt", "d.h", "dept", "dr", "e.g", "etc", "fig",
    "gen", "ggf", "hon", "i.e", "inc", "inkl", "jr", "ltd", "mio", "mr",
    "mrs", "ms", "no", "nr", "prof", "rev", "sen", "sr", "st", "str",
    "u.s", "vs", "z.b",
}


def _sentence_boundary_positions(text: str) -> list[int]:
    """Return likely sentence/paragraph ends without splitting common abbreviations."""
    positions: set[int] = set()
    for match in _SENTENCE_END_RE.finditer(text):
        punctuation = match.group(0)
        if punctuation.startswith("."):
            prefix = text[max(0, match.start() - 24):match.start()]
            token_match = re.search(r"([A-Za-z](?:[A-Za-z.]*)?)$", prefix)
            if token_match:
                token = token_match.group(1).rstrip(".").casefold()
                if token in _NON_TERMINAL_ABBREVIATIONS:
                    continue
                # Avoid treating a single-letter name initial as a sentence end.
                next_text = text[match.end():].lstrip()
                if len(token) == 1 and next_text[:1].isupper():
                    continue
        positions.add(match.end())
    positions.update(match.end() for match in _PARAGRAPH_END_RE.finditer(text))
    return sorted(position for position in positions if position > 0)


def _nearest_boundary(positions: list[int], target: int, low: int, high: int) -> int | None:
    """Choose the closest boundary in an inclusive range, preferring the earlier tie."""
    first = bisect_left(positions, low)
    last = bisect_right(positions, high)
    if first >= last:
        return None
    return min(positions[first:last], key=lambda position: (abs(position - target), position))


def _word_aligned_overlap_start(
    text: str, end: int, start: int, overlap: int,
) -> int:
    """Move the next chunk start to a nearby whitespace-delimited word boundary."""
    if overlap == 0:
        return end
    target = end - overlap
    tolerance = overlap // 10
    low = max(start + 1, target - tolerance)
    high = min(end, target + tolerance)
    candidates = [
        position for position in range(max(1, low), min(len(text), high) + 1)
        if text[position - 1].isspace() != (position < len(text) and text[position].isspace())
    ]
    if not candidates:
        return target
    return min(candidates, key=lambda position: (abs(position - target), position))


def _iter_chunks(
    text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP,
) -> Iterator[tuple[int, str]]:
    """Yield sentence-aware character chunks with word-aligned overlap."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    if not text:
        return

    sentence_ends = _sentence_boundary_positions(text)
    length = len(text)
    tolerance = size // 10
    max_last_chunk = size + (size * 30 // 100)
    start = 0

    while start < length:
        remaining = length - start
        # When only one final chunk remains, allow it to grow by up to 30%
        # instead of creating a tiny trailing chunk.
        if remaining <= max_last_chunk:
            yield start, text[start:]
            break

        target_end = start + size
        low = start + size - tolerance
        high = min(length, target_end + tolerance)
        end = _nearest_boundary(sentence_ends, target_end, low, high)
        if end is None or end - start <= overlap:
            # No safe sentence boundary was found in the allowed range.
            end = min(target_end, length)

        next_start = _word_aligned_overlap_start(text, end, start, overlap)
        if next_start <= start:
            # Very large overlaps plus a short sentence can otherwise prevent
            # forward progress. The hard character window is the safe fallback.
            end = min(target_end, length)
            next_start = end - overlap
            if next_start <= start:
                next_start = start + 1

        yield start, text[start:end]
        start = next_start


def _count_chunks(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> int:
    """Count chunks using the exact same boundary decisions as indexing."""
    return sum(1 for _ in _iter_chunks(text, size, overlap))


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
    "_stable_document_id", "_sha256_file", "_iter_chunks", "_count_chunks", "_chunks",
    "_normalise_vector",
]
