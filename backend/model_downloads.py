"""Optional downloads for the three recommended InvenLens GGUF files."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .model_paths import KNOWLEDGE_MODELS_DIR, LLM_MODELS_DIR


# Full-file checksums are used only to verify these three downloads. Normal
# model startup and identity checks read only the first 100 KiB.
TRUSTED_DEFAULT_MODEL_SHA256_BY_FILENAME: dict[str, str] = {
    "lfm3-1.7b-q8_0.gguf": "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    "bge-m3.f16.gguf": "a8d0847ea726e827a3318974f04b2895f5b59481bf6441357a21f38425d0ceff",
    "bge-reranker-v2-m3-fp16.gguf": "5df93be121c09c43432102ad2b9569d369ccb85c209ca7583e8ccd28f0e41b88",
}


@dataclass(frozen=True, slots=True)
class SuggestedModel:
    """A model suggested in the InvenLens first-run control window."""

    key: str
    title: str
    filename: str
    source_url: str
    estimated_size_bytes: int
    size_label: str
    destination_dir: Path

    @property
    def destination(self) -> Path:
        return self.destination_dir / self.filename

    @property
    def download_url(self) -> str:
        """Convert a Hugging Face model-card URL into its file-download URL."""
        return self.source_url.replace("/blob/", "/resolve/") + "?download=true"


GB = 1000**3

SUGGESTED_MODELS: dict[str, SuggestedModel] = {
    "chat": SuggestedModel(
        key="chat",
        title="Chat model · LFM3 1.7B Q8_0",
        filename="LFM3-1.7B-Q8_0.gguf",
        source_url=(
            "https://huggingface.co/kalle07/embedder_collection/"
            "blob/main/LFM3-1.7B-Q8_0.gguf"
        ),
        estimated_size_bytes=round(1.85 * GB),
        size_label="about 1.85 GB",
        destination_dir=LLM_MODELS_DIR,
    ),
    "embedder": SuggestedModel(
        key="embedder",
        title="Embedding model · BGE-M3 F16",
        filename="bge-m3.F16.gguf",
        source_url=(
            "https://huggingface.co/kalle07/embedder_collection/"
            "blob/main/bge-m3.F16.gguf"
        ),
        estimated_size_bytes=round(1.16 * GB),
        size_label="about 1.16 GB",
        destination_dir=KNOWLEDGE_MODELS_DIR,
    ),
    "reranker": SuggestedModel(
        key="reranker",
        title="Reranker · BGE-Reranker-v2-M3 FP16",
        filename="bge-reranker-v2-m3-FP16.gguf",
        source_url=(
            "https://huggingface.co/kalle07/embedder_collection/"
            "blob/main/bge-reranker-v2-m3-FP16.gguf"
        ),
        estimated_size_bytes=round(1.16 * GB),
        size_label="about 1.16 GB",
        destination_dir=KNOWLEDGE_MODELS_DIR,
    ),
}

ProgressCallback = Callable[[int, int], None]


class DownloadCancelledError(RuntimeError):
    """Raised when a InvenLens model download is cancelled by the user."""


def suggested_model(key: str) -> SuggestedModel:
    """Return a configured model or raise a clear error for an unknown key."""
    try:
        return SUGGESTED_MODELS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown suggested model: {key!r}") from exc


def download_suggested_model(
    key: str,
    *,
    cancel_event: threading.Event,
    progress_callback: ProgressCallback | None = None,
    response_callback: Callable[[object | None], None] | None = None,
) -> Path:
    """Download one GGUF to its model folder using a temporary partial file.

    The final file is published atomically only after the transfer completes
    and its GGUF magic header has been verified. Existing files are never
    overwritten.
    """
    model = suggested_model(key)
    destination = model.destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        raise FileExistsError(f"The model already exists: {destination}")

    partial = destination.with_name(destination.name + ".part")
    partial.unlink(missing_ok=True)
    request = Request(
        model.download_url,
        headers={
            "User-Agent": "InvenLens/1.0 (local GGUF model downloader)",
            "Accept": "application/octet-stream",
        },
    )

    response = None
    try:
        if cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before it started.")

        try:
            response = urlopen(request, timeout=30)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Could not download {model.filename}: {exc}") from exc

        if response_callback is not None:
            response_callback(response)

        header_length = response.headers.get("Content-Length")
        try:
            total_bytes = int(header_length) if header_length else model.estimated_size_bytes
        except (TypeError, ValueError):
            total_bytes = model.estimated_size_bytes
        if total_bytes <= 0:
            total_bytes = model.estimated_size_bytes

        downloaded = 0
        full_digest = hashlib.sha256()
        if progress_callback is not None:
            progress_callback(downloaded, total_bytes)

        with partial.open("wb") as output:
            while True:
                if cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled.")
                try:
                    chunk = response.read(1024 * 1024)
                except (TimeoutError, OSError) as exc:
                    if cancel_event.is_set():
                        raise DownloadCancelledError("Download cancelled.") from exc
                    raise RuntimeError(f"Connection interrupted while downloading {model.filename}: {exc}") from exc
                if not chunk:
                    break
                output.write(chunk)
                full_digest.update(chunk)
                downloaded += len(chunk)
                if progress_callback is not None:
                    progress_callback(downloaded, total_bytes)

        if cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before finalizing the file.")

        actual_size = partial.stat().st_size
        if header_length:
            try:
                expected_size = int(header_length)
            except ValueError:
                expected_size = 0
            if expected_size > 0 and actual_size != expected_size:
                raise RuntimeError(
                    f"Incomplete download for {model.filename}: "
                    f"received {actual_size:,} of {expected_size:,} bytes."
                )

        with partial.open("rb") as downloaded_file:
            if downloaded_file.read(4) != b"GGUF":
                raise RuntimeError(
                    f"The downloaded file is not a valid GGUF file: {model.filename}"
                )

        expected_sha256 = TRUSTED_DEFAULT_MODEL_SHA256_BY_FILENAME.get(
            model.filename.casefold()
        )
        actual_sha256 = full_digest.hexdigest()
        if expected_sha256 is None:
            raise RuntimeError(
                f"No trusted full-file SHA-256 is configured for default model {model.filename}."
            )
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Full SHA-256 verification failed for {model.filename}. "
                f"Expected {expected_sha256}, received {actual_sha256}. "
                "The incomplete or modified file was not installed."
            )

        if cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before saving the model.")
        if destination.exists():
            raise FileExistsError(f"The model appeared during download: {destination}")
        os.replace(partial, destination)
        return destination
    finally:
        if response_callback is not None:
            response_callback(None)
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            # A transient scanner lock must not mask the original transfer error.
            pass
