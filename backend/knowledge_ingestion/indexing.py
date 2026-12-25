"""Text chunk embedding and atomic vector-index version management."""

from __future__ import annotations
import hashlib
import logging
import os
from pathlib import Path
import re
import threading
import time
import uuid
from typing import Any
from ..knowledge_common import (
    CHUNKER_VERSION, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP,
    KnowledgeJobCancelled, _iter_chunks, _sha256_file_cancellable,
)

LOGGER = logging.getLogger(__name__)

class IngestionIndexingMixin:
    """Text chunk embedding and atomic vector-index version management."""

    def _index_text(
        self, text_path: Path, *, source_path: Path, source_type: str,
        library_id: str, topic_id: str | None, pdf_path: Path | None = None,
        progress_callback: Any | None = None, cancel_event: threading.Event | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_OVERLAP,
        force_reindex: bool = False, add_reference: bool = True,
    ) -> dict[str, Any]:
        text = self._validate_indexing_input(
            text_path, source_path, cancel_event, chunk_size, chunk_overlap
        )
        chunker_version = f"char-window-{chunk_size}-overlap-{chunk_overlap}-v1"
        file_hash = _sha256_file_cancellable(text_path, cancel_event)
        source_hash_path = source_path if source_type == "pdf" else text_path
        source_hash = _sha256_file_cancellable(source_hash_path, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeJobCancelled("Embedding stopped before index preparation.")
        stat = text_path.stat()
        embed_model = self.embedder_identity or self._model_identity(self.embedder_path)
        indexed_identity = self.store._parse_setting(self.store.settings().get("indexed_embedder_identity"))
        if (not getattr(self, "registry_enabled", False)
                and indexed_identity and indexed_identity != embed_model):
            raise RuntimeError("The loaded embedder does not match the model used by the existing vector index.")
        document_id, previous_document = self.store.upsert_document_pending(
            str(source_path), source_type, str(text_path), str(pdf_path) if pdf_path else None,
            file_hash, stat, embed_model, source_sha256=source_hash,
        )
        previous_profile = self.store.get_index_profile(document_id, embed_model, chunker_version)

        def restore_document_after_failure(exc: Exception) -> None:
            self.store.restore_index_profile(document_id, embed_model, chunker_version, previous_profile)
            previous_document_is_current = bool(
                previous_document and previous_document.get("active_index_version")
                and (previous_document.get("active_sha256") or previous_document.get("sha256")) == file_hash
            )
            if previous_document_is_current or (
                isinstance(exc, KnowledgeJobCancelled)
                and previous_document and previous_document.get("active_index_version")
            ):
                self.store.mark_document_ready(
                    document_id, previous_document["active_index_version"],
                    int(previous_document.get("chunk_count") or 0),
                    int(previous_document.get("embedding_dim") or 0),
                    str(previous_document.get("active_sha256") or previous_document.get("sha256") or file_hash),
                    str(previous_document.get("active_embedding_model") or embed_model),
                    str(previous_document.get("active_chunker_version") or CHUNKER_VERSION),
                )
            elif isinstance(exc, KnowledgeJobCancelled):
                self.store.mark_document_cancelled(document_id)
            else:
                self.store.mark_document_error(
                    document_id,
                    "Index write failed; previous vector profiles were retained but are stale for this content.",
                )

        if (not force_reindex and previous_profile and previous_profile.get("sha256") == file_hash
                and previous_profile.get("active_index_version")
                and previous_profile.get("index_status") == "ready"):
            # Reuse an existing index for this exact file/model/chunk-size/overlap
            # profile. Other chunk profiles remain stored independently.
            try:
                with self._jobs_lock:
                    if cancel_event is not None and cancel_event.is_set():
                        raise KnowledgeJobCancelled("Embedding stopped before profile reuse was committed.")
                    with self.vector_access_lock.write_lock():
                        self.store.commit_index_activation(
                            library_id=library_id, document_id=document_id, topic_id=topic_id,
                            embedding_model=embed_model, chunker_version=chunker_version,
                            index_version=str(previous_profile["active_index_version"]),
                            file_hash=file_hash,
                            chunk_count=int(previous_profile.get("chunk_count") or 0),
                            embedding_dim=int(previous_profile.get("embedding_dim") or 0),
                            add_reference=add_reference,
                        )
            except Exception as exc:
                restore_document_after_failure(exc)
                raise
            unchanged_chunks = int(previous_profile.get("chunk_count") or 0)
            if progress_callback:
                progress_callback(phase="unchanged", phase_completed=1, phase_total=1,
                                  message=(f"Already indexed with {chunk_size:,}/{chunk_overlap:,} chunk settings: "
                                           f"{unchanged_chunks:,} chunks; skipped embedding."))
            return {"document_id": document_id, "status": "unchanged", "chunks": unchanged_chunks}

        index_version = uuid.uuid4().hex
        old_version = previous_profile.get("active_index_version") if previous_profile else None
        table = None
        vector_cleanup_pending = False
        vector_cleanup_queued = False
        try:
            self.store.begin_index_profile(
                document_id, embed_model, chunker_version, chunk_size, chunk_overlap, file_hash
            )
            if cancel_event is not None and cancel_event.is_set():
                raise KnowledgeJobCancelled("Embedding stopped before opening the vector index.")
            _db, table = self._vector_db()
            try:
                retry_result = self._retry_pending_index_version_cleanups(table)
            except Exception:
                LOGGER.exception("Could not retry previously pending vector cleanup; continuing with indexing.")
                retry_result = {"cleaned": 0, "pending": -1}
            if retry_result.get("pending"):
                LOGGER.warning(
                    "%s previously obsolete vector index version(s) still await cleanup.",
                    retry_result["pending"],
                )
            if cancel_event is not None and cancel_event.is_set():
                raise KnowledgeJobCancelled("Embedding stopped before vector generation.")
            batch: list[dict[str, Any]] = []
            chunk_count = 0
            dimension: int | None = None
            page_markers = [
                (match.start(), int(match.group(1)))
                for match in re.finditer(r"Page\s+Number:\s*(\d+)\s+of\s+\d+", text, re.IGNORECASE)
            ]
            marker_positions = [item[0] for item in page_markers]

            def page_for(offset: int) -> int | None:
                if not page_markers:
                    return None
                from bisect import bisect_right
                position = bisect_right(marker_positions, offset) - 1
                return page_markers[max(0, position)][1]

            # Match the original add-on: sequential embedder.embed("Document: " + chunk)
            # calls, 1,500-character chunks, 150-character overlap, then batched
            # LanceDB writes. The original database used a 1,024-row write buffer.
            source_length = len(text)
            chunk_step = chunk_size - chunk_overlap
            total_chunks = ((max(0, source_length - 1) // chunk_step) + 1) if source_length else 0
            started = time.perf_counter()
            embedding_seconds = 0.0
            write_seconds = 0.0
            last_report = started
            embedded_chars = 0
            if progress_callback:
                progress_callback(
                    phase="embedding", phase_completed=0, phase_total=total_chunks,
                    elapsed_seconds=0.0, rate_per_second=0.0,
                    message=(f"Prepared {len(text):,} characters into {total_chunks:,} chunks "
                             f"({chunk_size:,} chars, {chunk_overlap:,} overlap). "
                             "Starting sequential embedding."),
                    details={
                        "text_characters": len(text), "text_mebibytes": len(text.encode("utf-8")) / 1024 / 1024,
                        "total_chunks": total_chunks, "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap, "batch_rows": 1024,
                        "embedding_model": Path(self.embedder_path).name,
                        "gpu_layers": self.store._parse_setting(
                            self.store.settings().get("embedder_gpu_layers"), -1
                        ),
                        "cpu_threads": max(1, os.cpu_count() or 8),
                        "n_batch": 2048, "n_ubatch": 2048, "n_ctx": 4096,
                    },
                )
            with self.embedder_lock:
                embedder = self.embedder
                if embedder is None:
                    raise RuntimeError("The embedder was unloaded during indexing.")
                for index, (offset, chunk) in enumerate(_iter_chunks(text, chunk_size, chunk_overlap)):
                    if cancel_event is not None and cancel_event.is_set():
                        raise KnowledgeJobCancelled("Embedding stopped by user.")
                    embed_started = time.perf_counter()
                    vector = self._embed_text(chunk, purpose="document")
                    embedding_seconds += time.perf_counter() - embed_started
                    embedded_chars += len(chunk)
                    if dimension is None:
                        dimension = len(vector)
                    elif len(vector) != dimension:
                        raise RuntimeError("The embedder returned inconsistent vector dimensions within one document.")
                    batch.append({
                        "chunk_id": uuid.uuid4().hex,
                        "document_id": document_id,
                        "index_version": index_version,
                        "chunk_index": index,
                        "text": chunk,
                        "page_start": page_for(offset),
                        "page_end": page_for(min(len(text), offset + len(chunk))),
                        "char_start": offset,
                        "char_end": offset + len(chunk),
                        "token_count": max(1, round(len(chunk) / 4.0)),
                        "content_hash": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                        "embedding_model": embed_model,
                        "vector": vector,
                    })
                    if len(batch) >= 1024:
                        write_started = time.perf_counter()
                        with self.vector_access_lock.write_lock():
                            table.add(batch)
                        write_seconds += time.perf_counter() - write_started
                        chunk_count += len(batch)
                        batch.clear()
                    now = time.perf_counter()
                    done = index + 1
                    if progress_callback and (done == total_chunks or done % 10 == 0 or now - last_report >= 1.0):
                        elapsed = max(now - started, 1e-6)
                        chunks_per_second = done / elapsed
                        eta_seconds = max(0, total_chunks - done) / chunks_per_second if chunks_per_second else None
                        average_embedding_ms = embedding_seconds * 1000.0 / done
                        progress_callback(
                            phase="embedding", phase_completed=done, phase_total=total_chunks,
                            rate_per_second=chunks_per_second, elapsed_seconds=elapsed,
                            message=(f"Embedding: {done:,}/{total_chunks:,} chunks · "
                                     f"{chunks_per_second:.2f} chunks/s · "
                                     f"average {average_embedding_ms:.1f} ms/chunk · "
                                     f"{embedded_chars / 1024 / 1024:.2f} MiB text processed"),
                            details={"embedding_seconds": embedding_seconds, "lancedb_write_seconds": write_seconds,
                                     "characters_embedded": embedded_chars, "batch_rows_pending": len(batch),
                                     "average_embedding_ms": average_embedding_ms,
                                     "estimated_remaining_seconds": eta_seconds},
                        )
                        last_report = now
                if cancel_event is not None and cancel_event.is_set():
                    raise KnowledgeJobCancelled("Embedding stopped by user.")
                if batch:
                    write_started = time.perf_counter()
                    with self.vector_access_lock.write_lock():
                        table.add(batch)
                    write_seconds += time.perf_counter() - write_started
                    chunk_count += len(batch)
                    batch.clear()
                # A stop may arrive while the final LanceDB batch is being
                # committed. Do not activate this temporary version afterward.
                if cancel_event is not None and cancel_event.is_set():
                    raise KnowledgeJobCancelled("Embedding stopped by user.")
            if progress_callback:
                elapsed = max(time.perf_counter() - started, 1e-6)
                progress_callback(
                    phase="vector_commit", phase_completed=chunk_count, phase_total=max(chunk_count, 1),
                    rate_per_second=chunk_count / elapsed, elapsed_seconds=elapsed,
                    message=(f"Committing {chunk_count:,} vectors to LanceDB · "
                             f"embedding {embedding_seconds:.1f}s · database writes {write_seconds:.1f}s"),
                    details={"embedding_seconds": embedding_seconds, "lancedb_write_seconds": write_seconds,
                             "characters_embedded": embedded_chars},
                )
            if chunk_count == 0 or dimension is None:
                raise ValueError("No chunks were generated from the text file.")
            # Recheck immediately before the atomic active-version switch. A
            # cancelled run must never expose an incomplete replacement index.
            if cancel_event is not None and cancel_event.is_set():
                raise KnowledgeJobCancelled("Embedding stopped by user.")
            # Add the library/topic association before switching active version.
            # If a target topic vanished during the job, the previous index stays active.
            # Serialize Stop against the active-version metadata switch.  The
            # lock makes the check and commit one indivisible per-document
            # boundary: either cancellation wins first and rollback runs, or
            # a complete index version becomes active before Stop is applied.
            with self._jobs_lock:
                if cancel_event is not None and cancel_event.is_set():
                    raise KnowledgeJobCancelled("Embedding stopped before index activation.")
                with self.vector_access_lock.write_lock():
                    self.store.commit_index_activation(
                        library_id=library_id, document_id=document_id, topic_id=topic_id,
                        embedding_model=embed_model, chunker_version=chunker_version,
                        index_version=index_version, file_hash=file_hash,
                        chunk_count=chunk_count, embedding_dim=dimension,
                        add_reference=add_reference,
                    )
            if progress_callback:
                elapsed = max(time.perf_counter() - started, 1e-6)
                progress_callback(
                    phase="indexed", phase_completed=total_chunks or chunk_count, phase_total=total_chunks or chunk_count,
                    rate_per_second=chunk_count / elapsed, elapsed_seconds=elapsed,
                    message=(f"Indexed {chunk_count:,} chunks · {chunk_count / elapsed:.2f} chunks/s · "
                             f"embedding {embedding_seconds:.1f}s · LanceDB writes {write_seconds:.1f}s"),
                    details={"embedding_seconds": embedding_seconds, "lancedb_write_seconds": write_seconds,
                             "characters_embedded": embedded_chars},
                )
        except Exception as exc:
            if table is not None:
                try:
                    with self.vector_access_lock.write_lock():
                        table.delete(f"index_version = '{index_version}'")
                except Exception as cleanup_exc:
                    cleanup_queued = self._record_pending_index_version_cleanup(
                        document_id, index_version, cleanup_exc
                    )
                    if not cleanup_queued and progress_callback:
                        progress_callback(
                            phase="warning", phase_completed=1, phase_total=1,
                            message=(
                                "WARNING: The failed index version could not be deleted, "
                                "and its cleanup retry could not be saved. Run vector "
                                "maintenance after resolving the storage error."
                            ),
                            details={
                                "document_id": document_id,
                                "index_version": index_version,
                                "vector_cleanup_pending": True,
                                "vector_cleanup_queued": False,
                            },
                        )
            # Existing vectors are retained physically; the previous active
            # metadata is restored when it is still valid, and otherwise the
            # document remains unavailable until a complete new version exists.
            restore_document_after_failure(exc)
            raise
        if old_version:
            try:
                with self.vector_access_lock.write_lock():
                    table.delete(f"index_version = '{old_version}'")
            except Exception as cleanup_exc:
                # The new version is already active. Queue exact old-version cleanup;
                # active-version filtering keeps these rows out of retrieval.
                vector_cleanup_queued = self._record_pending_index_version_cleanup(
                    document_id, str(old_version), cleanup_exc
                )
                vector_cleanup_pending = True
        if getattr(self, "registry_enabled", False):
            self.store.set_embedder_dimension(embed_model, dimension)
            self.store.set_embedder_setting(embed_model, "indexed_embedder_identity", embed_model)
        else:
            self.store.set_setting("embedding_dimension", dimension)
            self.store.set_setting("indexed_embedder_identity", embed_model)
        return {
            "document_id": document_id,
            "status": "indexed",
            "chunks": chunk_count,
            "vector_cleanup_pending": vector_cleanup_pending,
            "vector_cleanup_queued": vector_cleanup_queued,
        }

    def _validate_indexing_input(
        self, text_path: Path, source_path: Path, cancel_event: threading.Event | None,
        chunk_size: int, chunk_overlap: int,
    ) -> str:
        """Validate index prerequisites and load UTF-8 source text."""
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeJobCancelled("Embedding stopped by user.")
        if self.embedder is None or not self.embedder_path:
            raise RuntimeError("Activate a library with a registered embedder before indexing files.")
        text = text_path.read_text(encoding="utf-8", errors="replace")
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeJobCancelled("Embedding stopped after source text was read.")
        if not text.strip():
            raise ValueError(f"No extractable text found in {source_path.name}; scanned PDFs need OCR first.")
        if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
        return text
