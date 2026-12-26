"""Fast model-file identity based on a 100 KiB prefix and total file size.

Runtime model identity reads only the first 100 KiB of a GGUF file.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Callable

PREFIX_FINGERPRINT_BYTES = 100 * 1024


class ModelChangedDuringFingerprintError(RuntimeError):
    """Raised when a model file changes while its prefix is being fingerprinted."""


@dataclass(frozen=True, slots=True)
class ModelFingerprint:
    """Stable lightweight identity for one model file revision."""

    prefix_sha256: str
    file_size: int

    @property
    def identity(self) -> str:
        """Return the prefix digest and file size as one unambiguous identity."""
        return f"{self.file_size}:{self.prefix_sha256}"


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(getattr(stat, "st_ctime_ns", 0)),
        int(getattr(stat, "st_dev", 0)),
        int(getattr(stat, "st_ino", 0)),
    )


def get_model_fingerprint(
    model_path: str | os.PathLike[str],
    *,
    cancel_check: Callable[[], None] | None = None,
) -> ModelFingerprint:
    """Hash only the first 100 KiB and return the total file size separately."""
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    before = _stat_signature(path)
    if callable(cancel_check):
        cancel_check()

    with path.open("rb") as handle:
        prefix = handle.read(PREFIX_FINGERPRINT_BYTES)

    if callable(cancel_check):
        cancel_check()
    after = _stat_signature(path)
    if after != before or len(prefix) != min(before[0], PREFIX_FINGERPRINT_BYTES):
        raise ModelChangedDuringFingerprintError(
            f"Model file changed while its first {PREFIX_FINGERPRINT_BYTES:,} bytes "
            f"were fingerprinted: {path}. Retry the model load."
        )

    return ModelFingerprint(
        prefix_sha256=hashlib.sha256(prefix).hexdigest(),
        file_size=before[0],
    )


__all__ = [
    "PREFIX_FINGERPRINT_BYTES",
    "ModelChangedDuringFingerprintError",
    "ModelFingerprint",
    "get_model_fingerprint",
]
