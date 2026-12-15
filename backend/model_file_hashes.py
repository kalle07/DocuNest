"""Persistent SHA-256 verification and caching for loaded GGUF model files.

The three built-in ModelChat models have trusted SHA-256 values. Other GGUFs
are accepted on first load and their content hashes are cached for later
metadata-based cache validation.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from .storage.paths import APP_DATA_DIR

LOGGER = logging.getLogger("modelchat.model_hashes")

# Trusted checksums supplied for the three recommended built-in models.
# Matching is by exact filename (case-insensitive), not by parent directory.
TRUSTED_MODEL_SHA256_BY_FILENAME: dict[str, str] = {
    "lfm3-1.7b-q8_0.gguf": "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    "bge-m3.f16.gguf": "a8d0847ea726e827a3318974f04b2895f5b59481bf6441357a21f38425d0ceff",
    "bge-reranker-v2-m3-fp16.gguf": "5df93be121c09c43432102ad2b9569d369ccb85c209ca7583e8ccd28f0e41b88",
}

MODEL_HASH_CACHE_DB = APP_DATA_DIR / "settings" / "model_hash_cache.sqlite3"
_HASH_CHUNK_SIZE = 8 * 1024 * 1024
_CACHE_LOCK = threading.RLock()
_PATH_LOCKS: dict[str, threading.RLock] = {}


class ModelIntegrityError(ValueError):
    """Raised when a built-in model does not match its trusted checksum."""


class ModelChangedDuringHashError(RuntimeError):
    """Raised if a model file changes while its checksum is being calculated."""


def _resolved_model_path(model_path: str | os.PathLike[str]) -> Path:
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    return path


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(getattr(stat, "st_ctime_ns", 0)),
        int(getattr(stat, "st_dev", 0)),
        int(getattr(stat, "st_ino", 0)),
    )


def _normalised_cache_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve(strict=True)))


def _path_lock(cache_key: str) -> threading.RLock:
    """Return a per-file lock so concurrent requests do not hash one file twice."""
    with _CACHE_LOCK:
        lock = _PATH_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[cache_key] = lock
        return lock


def _connect_cache() -> sqlite3.Connection:
    cache_path = Path(MODEL_HASH_CACHE_DB)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(cache_path, timeout=15.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 15000")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS model_file_hashes (
            model_path TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            ctime_ns INTEGER NOT NULL,
            file_device INTEGER NOT NULL,
            file_inode INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            checked_at TEXT NOT NULL
        )
        """
    )
    return connection


@contextmanager
def _cache_connection() -> Iterator[sqlite3.Connection]:
    connection = _connect_cache()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _read_cached_hash(
    cache_key: str,
    signature: tuple[int, int, int, int, int],
) -> str | None:
    try:
        with _CACHE_LOCK:
            with _cache_connection() as connection:
                row = connection.execute(
                    "SELECT file_size,mtime_ns,ctime_ns,file_device,file_inode,sha256 "
                    "FROM model_file_hashes WHERE model_path=?",
                    (cache_key,),
                ).fetchone()
        if row is None:
            return None
        cached_signature = tuple(
            int(row[key])
            for key in ("file_size", "mtime_ns", "ctime_ns", "file_device", "file_inode")
        )
        if cached_signature != signature:
            return None
        digest = str(row["sha256"] or "").lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            return None
        return digest
    except (OSError, sqlite3.Error) as exc:
        LOGGER.warning("Could not read the model SHA-256 cache: %s", exc)
        return None


def _write_cached_hash(
    path: Path,
    cache_key: str,
    signature: tuple[int, int, int, int, int],
    digest: str,
) -> None:
    try:
        with _CACHE_LOCK:
            with _cache_connection() as connection:
                connection.execute(
                    "INSERT INTO model_file_hashes(" 
                    "model_path,filename,file_size,mtime_ns,ctime_ns,file_device,file_inode,sha256,checked_at"
                    ") VALUES(?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(model_path) DO UPDATE SET "
                    "filename=excluded.filename,file_size=excluded.file_size,"
                    "mtime_ns=excluded.mtime_ns,ctime_ns=excluded.ctime_ns,"
                    "file_device=excluded.file_device,file_inode=excluded.file_inode,"
                    "sha256=excluded.sha256,checked_at=excluded.checked_at",
                    (
                        cache_key,
                        path.name,
                        *signature,
                        digest,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
    except (OSError, sqlite3.Error) as exc:
        # Integrity verification still succeeds if persistence is unavailable;
        # the file will simply need to be hashed again next time.
        LOGGER.warning("Could not persist the model SHA-256 cache: %s", exc)


def _hash_file(
    path: Path,
    *,
    cancel_check: Callable[[], None] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    total_bytes: int,
) -> str:
    digest = hashlib.sha256()
    bytes_read = 0
    next_progress = 0
    with path.open("rb") as file_handle:
        while True:
            if callable(cancel_check):
                cancel_check()
            block = file_handle.read(_HASH_CHUNK_SIZE)
            if not block:
                break
            digest.update(block)
            bytes_read += len(block)
            if callable(progress_callback):
                percent = 100.0 if total_bytes <= 0 else min(100.0, bytes_read * 100.0 / total_bytes)
                if percent >= next_progress or bytes_read == total_bytes:
                    progress_callback({
                        "stage": "hashing_model_file",
                        "bytes_read": bytes_read,
                        "total_bytes": total_bytes,
                        "percent": percent,
                    })
                    next_progress = int(percent) + 1
    if callable(cancel_check):
        cancel_check()
    return digest.hexdigest()


def get_model_file_sha256(
    model_path: str | os.PathLike[str],
    *,
    cancel_check: Callable[[], None] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Return a verified content hash, reusing it while file metadata is stable.

    Cache validity is based on absolute path, size, mtime, ctime, device and
    inode. A cache hit still compares the cached digest against the trusted
    checksum for one of the three built-in filenames. Unknown/custom models
    are accepted after their first full SHA-256 calculation.
    """
    path = _resolved_model_path(model_path)
    cache_key = _normalised_cache_key(path)
    expected = TRUSTED_MODEL_SHA256_BY_FILENAME.get(path.name.casefold())

    # One file is hashed at most once concurrently in this process. Different
    # model files retain independent locks and can be verified independently.
    with _path_lock(cache_key):
        signature_before = _stat_signature(path)
        if callable(cancel_check):
            cancel_check()

        cached_digest = _read_cached_hash(cache_key, signature_before)
        if cached_digest is not None:
            if expected is not None and cached_digest != expected:
                raise ModelIntegrityError(
                    f"SHA-256 verification failed for built-in model '{path.name}'. "
                    f"Expected {expected}, found {cached_digest}. The file was not loaded."
                )
            if callable(progress_callback):
                progress_callback({"stage": "hash_cache_hit", "model_path": str(path), "percent": 100.0})
            return cached_digest

        if callable(progress_callback):
            progress_callback({
                "stage": "hashing_model_file",
                "model_path": str(path),
                "bytes_read": 0,
                "total_bytes": signature_before[0],
                "percent": 0.0,
            })
        digest = _hash_file(
            path,
            cancel_check=cancel_check,
            progress_callback=progress_callback,
            total_bytes=signature_before[0],
        )
        signature_after = _stat_signature(path)
        if signature_after != signature_before:
            raise ModelChangedDuringHashError(
                f"Model file changed while its SHA-256 was being calculated: {path}. "
                "Retry the model load."
            )

        # Cache even a mismatching built-in file. With unchanged metadata the next
        # startup can reject it immediately instead of hashing the same bad file.
        _write_cached_hash(path, cache_key, signature_after, digest)

        if expected is not None and digest != expected:
            raise ModelIntegrityError(
                f"SHA-256 verification failed for built-in model '{path.name}'. "
                f"Expected {expected}, found {digest}. The file was not loaded."
            )
        return digest


__all__ = [
    "MODEL_HASH_CACHE_DB",
    "TRUSTED_MODEL_SHA256_BY_FILENAME",
    "ModelIntegrityError",
    "ModelChangedDuringHashError",
    "get_model_file_sha256",
]
