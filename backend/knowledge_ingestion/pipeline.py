"""Ingestion execution pipeline and terminal job-state persistence."""

from __future__ import annotations
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any
from ..knowledge_common import (
    DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, KnowledgeJobCancelled,
    _normalise_parser_config, _sha256_file_cancellable,
)

class IngestionPipelineMixin:
    """Execute parse/embed pipelines and persist terminal job summaries."""

    def _run_ingestion(
        self, job_id: str, plan: list[tuple[Path, str | None]], library_id: str,
        mode: str = "parse_and_embed", parser_config: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_OVERLAP,
        refresh_options: dict[str, Any] | None = None,
    ) -> None:
        # Serialize the queued -> running transition with cancel_ingestion().
        with self._jobs_lock:
            if cancel_event is not None and cancel_event.is_set():
                current_job = self.store.get_job(job_id) or {}
                if current_job.get("status") != "cancelled":
                    self.store.update_job(
                        job_id, status="cancelled", phase="cancelled",
                        message="Ingestion cancelled before processing started.",
                    )
                return
            self.store.update_job(
                job_id, status="running", phase="starting", phase_completed=0,
                phase_total=len(plan),
                message=f"Starting {mode.replace('_', ' ')} for {len(plan)} source(s).",
            )
        refresh_mode = bool(refresh_options and refresh_options.get("enabled"))
        self._set_ingestion_operation_phase(
            job_id, "ingestion_starting",
            "Starting full document refresh." if refresh_mode else f"Starting {mode.replace('_', ' ')} ingestion.",
        )

        errors: list[str] = []
        results: list[dict[str, Any]] = []
        indexed = parsed = unchanged = 0
        total_started = time.perf_counter()
        embedding_summary: dict[str, Any] = {}
        refresh_reset_summary: dict[str, Any] = {}
        embedding_started: float | None = None
        embedding_completed_chunks = 0
        embedding_seconds_total = 0.0
        write_seconds_total = 0.0

        try:
            with self.library_switch_lock, self.index_lock:
                if refresh_mode:
                    target_embedder = str(refresh_options.get("embedder_id") or "")
                    current_embedder = str(
                        self.embedder_identity or self._model_identity(self.embedder_path)
                    )
                    if self.embedder is None or not target_embedder or current_embedder != target_embedder:
                        raise RuntimeError(
                            "The loaded embedder no longer matches the library's assigned embedder. "
                            "Activate the library and retry Refresh all documents."
                        )
                batch_pdf_paths: dict[str, Path] = {}
                batch_pdf_errors: dict[str, str] = {}
                selected_pdfs = list(dict.fromkeys(
                    path.resolve() for path, _topic_id in plan if path.suffix.lower() == ".pdf"
                ))

                # Parse-and-embed must finish parsing every selected PDF before
                # chunk preflight begins. This guarantees that the embedder's
                # denominator includes every file in the job, including a
                # single selected PDF.
                should_batch_parse = bool(
                    selected_pdfs and len(selected_pdfs) > 1
                    and mode in {"parse", "parse_and_embed"}
                )
                if should_batch_parse:
                    def report_batch(**info: Any) -> None:
                        phase = str(info.pop("phase", "pdf_conversion"))
                        message = str(info.pop("message", ""))
                        details = info.pop("details", {})
                        allowed = {"phase_completed", "phase_total", "rate_per_second", "elapsed_seconds"}
                        values = {key: value for key, value in info.items() if key in allowed}
                        self._set_ingestion_operation_phase(job_id, phase, message)
                        self.store.update_job(
                            job_id, phase=phase, message=message or phase,
                            details_json={"mode": mode, "batch_pdf_count": len(selected_pdfs), **details},
                            **values,
                        )

                    batch_pdf_paths, batch_pdf_errors = self._convert_pdfs(
                        selected_pdfs, progress_callback=report_batch,
                        parser_config=parser_config, cancel_event=cancel_event,
                        force_reparse=(mode == "parse" or refresh_mode),
                    )
                elif mode == "parse_and_embed" and len(selected_pdfs) == 1:
                    single_pdf = selected_pdfs[0]

                    def report_single_pdf(**info: Any) -> None:
                        phase = str(info.pop("phase", "pdf_conversion"))
                        message = str(info.pop("message", ""))
                        details = info.pop("details", {})
                        allowed = {"phase_completed", "phase_total", "rate_per_second", "elapsed_seconds"}
                        values = {name: value for name, value in info.items() if name in allowed}
                        self._set_ingestion_operation_phase(job_id, phase, message)
                        self.store.update_job(
                            job_id, phase=phase, message=message or phase,
                            details_json={"mode": mode, "pdf_count": 1, **details}, **values,
                        )

                    try:
                        batch_pdf_paths[str(single_pdf)] = self._convert_pdf(
                            single_pdf, progress_callback=report_single_pdf,
                            parser_config=parser_config, cancel_event=cancel_event,
                            force_reparse=refresh_mode,
                        )
                    except Exception as exc:
                        batch_pdf_errors[str(single_pdf)] = f"{type(exc).__name__}: {exc}"

                if cancel_event is not None and cancel_event.is_set():
                    raise KnowledgeJobCancelled("PDF parsing stopped by user.")

                # Persist successful parse results before indexing. A failed
                # PDF remains a per-file error and is never included in the
                # embedding chunk count.
                if mode == "parse_and_embed":
                    _parser_values, _parser_cores, parser_hash = _normalise_parser_config(parser_config)
                    for source_path, topic_id in plan:
                        if cancel_event is not None and cancel_event.is_set():
                            raise KnowledgeJobCancelled("PDF parsing stopped by user.")
                        source_path = source_path.resolve()
                        if source_path.suffix.lower() != ".pdf":
                            continue
                        key = str(source_path)
                        text_path = batch_pdf_paths.get(key)
                        if text_path is None:
                            continue
                        try:
                            parsed_hash = _sha256_file_cancellable(text_path, cancel_event)
                            with self._jobs_lock:
                                if cancel_event is not None and cancel_event.is_set():
                                    raise KnowledgeJobCancelled("PDF parsing stopped by user.")
                                document_id = self.store.record_parsed_document(
                                    str(source_path), str(text_path), library_id, topic_id,
                                    str(source_path), parser_hash, parsed_sha256=parsed_hash,
                                    source_sha256=_sha256_file_cancellable(source_path, cancel_event),
                                    add_reference=not refresh_mode,
                                )
                                source_stat = source_path.stat()
                                text_stat = text_path.stat()
                                self.store.upsert_imported_source(
                                    str(source_path), _sha256_file_cancellable(source_path, cancel_event),
                                    "pdf", source_stat.st_size, source_stat.st_mtime_ns,
                                )
                                self.store.upsert_imported_source(
                                    str(text_path), parsed_hash, "txt", text_stat.st_size, text_stat.st_mtime_ns,
                                    str(source_path),
                                )
                            parsed += 1
                        except Exception as exc:
                            batch_pdf_errors[key] = f"Could not register parsed TXT: {type(exc).__name__}: {exc}"

                if refresh_mode and batch_pdf_errors:
                    failures = "; ".join(
                        f"{Path(path).name}: {error}" for path, error in sorted(batch_pdf_errors.items())
                    )
                    raise RuntimeError(
                        "Refresh stopped before replacing the vector database because PDF parsing failed: "
                        f"{failures}"
                    )

                prepared_items: dict[str, dict[str, Any]] = {}
                preflight_errors: dict[str, str] = {}
                total_embedding_chunks = 0
                total_selected_chunks = 0
                skipped_existing_chunks = 0
                total_text_characters = 0
                embedding_model = (
                    self.embedder_identity or self._model_identity(self.embedder_path)
                    if self.embedder_path else ""
                )
                refresh_profiles_by_path = (
                    refresh_options.get("chunk_profiles_by_path", {}) if refresh_mode else {}
                )
                default_profile_paths = {
                    str(item).casefold()
                    for item in (refresh_options.get("default_profile_paths") or [])
                } if refresh_mode else set()

                if mode != "parse":
                    # Count all chunks before the first embedder call. The
                    # progress denominator is based only on profiles that
                    # actually need embedding; already-indexed profiles are
                    # counted as skipped rather than inflating chunks/second.
                    self.store.update_job(
                        job_id, phase="chunk_counting", phase_completed=0,
                        phase_total=len(plan), rate_per_second=0.0, elapsed_seconds=0.0,
                        message=f"Counting chunks in {len(plan)} selected file(s) before embedding.",
                        details_json={
                            "mode": mode, "embedding_scope": "file" if len(plan) == 1 else "job",
                            "embedding_file_count": len(plan),
                            "chunk_settings_source": (
                                "saved_per_file_profiles_with_default_fallbacks"
                                if refresh_mode and refresh_options.get("default_profile_paths")
                                else "saved_per_file_profiles" if refresh_mode else "current_form_settings"
                            ),
                            **({} if refresh_mode else {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}),
                        },
                    )

                    for number, (raw_path, _topic_id) in enumerate(plan, 1):
                        if cancel_event is not None and cancel_event.is_set():
                            raise KnowledgeJobCancelled("Embedding preparation stopped by user.")
                        source_item = raw_path.resolve()
                        key = str(source_item)
                        self.store.update_job(
                            job_id, current_item=source_item.name,
                            phase="chunk_counting", phase_completed=number - 1,
                            phase_total=len(plan),
                            message=f"Counting chunks: {source_item.name} ({number}/{len(plan)}).",
                        )
                        try:
                            if source_item.suffix.lower() == ".pdf":
                                source_path = source_item
                                pdf_path = source_item
                                if mode == "parse_and_embed":
                                    if key in batch_pdf_errors:
                                        raise RuntimeError(batch_pdf_errors[key])
                                    text_path = batch_pdf_paths.get(key)
                                    if text_path is None:
                                        raise FileNotFoundError("PDF parsing did not produce a TXT file.")
                                else:
                                    text_path = source_item.with_suffix(".txt")
                                    if not text_path.is_file():
                                        raise FileNotFoundError(
                                            f"No sibling TXT found for {source_item.name}. Run Parse first."
                                        )
                                    if text_path.stat().st_mtime_ns < source_item.stat().st_mtime_ns:
                                        raise ValueError(
                                            f"TXT is older than source PDF: {text_path.name}. Run Parse first."
                                        )
                                source_type = "pdf"
                            else:
                                text_path = source_item
                                sibling_pdf = source_item.with_suffix(".pdf")
                                if sibling_pdf.is_file():
                                    if (mode == "embed"
                                            and source_item.stat().st_mtime_ns < sibling_pdf.stat().st_mtime_ns):
                                        raise ValueError(
                                            f"TXT is older than source PDF: {source_item.name}. Run Parse first."
                                        )
                                    source_path, pdf_path, source_type = sibling_pdf, sibling_pdf, "pdf"
                                else:
                                    source_path, pdf_path, source_type = source_item, None, "txt"

                            text = text_path.read_text(encoding="utf-8", errors="replace")
                            if not text.strip():
                                raise ValueError(
                                    f"No extractable text found in {source_path.name}; scanned PDFs need OCR first."
                                )
                            default_profile_used = False
                            if refresh_mode:
                                saved_profiles = refresh_profiles_by_path.get(key.casefold()) or []
                                if not saved_profiles:
                                    # Be defensive for queued/legacy refresh jobs:
                                    # documents without persisted profiles use the
                                    # same defaults as a new document ingestion.
                                    saved_profiles = [{
                                        "chunk_size": DEFAULT_CHUNK_SIZE,
                                        "chunk_overlap": DEFAULT_OVERLAP,
                                    }]
                                    default_profile_used = True
                                elif key.casefold() in default_profile_paths:
                                    default_profile_used = True
                                profiles: list[dict[str, int]] = []
                                for saved_profile in saved_profiles:
                                    profile_size = int(saved_profile["chunk_size"])
                                    profile_overlap = int(saved_profile["chunk_overlap"])
                                    if profile_size < 1 or profile_overlap < 0 or profile_overlap >= profile_size:
                                        raise ValueError(
                                            f"Invalid saved chunk settings: {profile_size}/{profile_overlap}."
                                        )
                                    step = profile_size - profile_overlap
                                    profile_chunks = (len(text) + step - 1) // step
                                    profiles.append({
                                        "chunk_size": profile_size,
                                        "chunk_overlap": profile_overlap,
                                        "chunk_count": profile_chunks,
                                    })
                            else:
                                step = chunk_size - chunk_overlap
                                file_chunks = (len(text) + step - 1) // step
                                profiles = [{
                                    "chunk_size": chunk_size,
                                    "chunk_overlap": chunk_overlap,
                                    "chunk_count": file_chunks,
                                }]
                            file_chunks = sum(int(profile["chunk_count"]) for profile in profiles)
                            file_hash = _sha256_file_cancellable(text_path, cancel_event)
                            # Every explicit selection is reindexed. Full refresh
                            # uses all saved profiles, or the standard defaults if
                            # metadata is missing; global form settings are ignored.
                            item = {
                                "source_path": source_path, "source_type": source_type,
                                "pdf_path": pdf_path, "text_path": text_path,
                                "text_characters": len(text), "file_hash": file_hash,
                                "chunk_count": file_chunks, "profiles": profiles,
                                "used_default_chunk_profile": default_profile_used,
                                "needs_embedding": True,
                            }
                            prepared_items[key] = item
                            total_text_characters += len(text)
                            total_selected_chunks += file_chunks
                            total_embedding_chunks += file_chunks
                        except Exception as exc:
                            preflight_errors[key] = f"{type(exc).__name__}: {exc}"
                        self.store.update_job(
                            job_id, phase="chunk_counting", phase_completed=number,
                            phase_total=len(plan), current_item=source_item.name,
                            message=f"Counted chunks in {number}/{len(plan)} files.",
                        )
                        self._set_ingestion_operation_phase(
                            job_id, "chunk_counting", f"Counting chunks in {source_item.name}."
                        )

                    if refresh_mode:
                        if preflight_errors or len(prepared_items) != len(plan):
                            failures = "; ".join(
                                f"{Path(path).name}: {error}"
                                for path, error in sorted(preflight_errors.items())
                            )
                            raise RuntimeError(
                                "Refresh stopped before replacing the vector database because one or more "
                                "documents could not be prepared with their effective per-file chunk settings. "
                                f"{failures}"
                            )
                        if cancel_event is not None and cancel_event.is_set():
                            raise KnowledgeJobCancelled("Refresh cancelled before replacing the vector database.")

                        # All current-parser outputs and every effective per-file
                        # chunk profile (saved or default) have been checked before the old vector table is
                        # made unavailable. The table is then recreated lazily
                        # with the current LanceDB schema and active embedder.
                        invalidation = self.store.invalidate_embedder_index_profiles(embedding_model)
                        reset_result = self.reset_active_embedder_vector_table(embedding_model)
                        refresh_reset_summary = {
                            "refresh_vector_table": reset_result,
                            "invalidated_profiles": invalidation.get("profiles", 0),
                            "documents_to_refresh": len(prepared_items),
                            "unindexed_documents_skipped": int(
                                refresh_options.get("skipped_unindexed_document_count") or 0
                            ),
                            "chunk_profiles_to_rebuild": sum(
                                len(item.get("profiles") or []) for item in prepared_items.values()
                            ),
                            "chunk_settings_source": (
                                "saved_per_file_profiles_with_default_fallbacks"
                                if any(item.get("used_default_chunk_profile") for item in prepared_items.values())
                                else "saved_per_file_profiles"
                            ),
                            "default_chunk_profile_documents": sum(
                                1 for item in prepared_items.values() if item.get("used_default_chunk_profile")
                            ),
                            "refresh_complete": False,
                        }
                        self.store.update_job(
                            job_id, phase="vector_table_rebuild", phase_completed=0,
                            phase_total=len(prepared_items),
                            message=(
                                "Old vector table removed after preflight; rebuilding with the current "
                                "database schema and saved per-file/default chunk settings."
                            ),
                            details_json={"mode": mode, **embedding_summary},
                        )

                    embedding_scope = "file" if len(plan) == 1 else "job"
                    embedding_label = (
                        f"Embedding {plan[0][0].name}" if embedding_scope == "file"
                        else f"Embedding entire job ({len(plan)} files)"
                    )
                    embedding_summary = {
                        "embedding_scope": embedding_scope,
                        "embedding_scope_label": embedding_label,
                        "embedding_file_count": len(plan),
                        "total_chunks": total_embedding_chunks,
                        "selected_file_chunks": total_selected_chunks,
                        "chunks_skipped_existing": skipped_existing_chunks,
                        "text_characters": total_text_characters,
                        "chunk_settings_source": (
                            "saved_per_file_profiles_with_default_fallbacks"
                            if refresh_mode and any(
                                item.get("used_default_chunk_profile") for item in prepared_items.values()
                            )
                            else "saved_per_file_profiles" if refresh_mode else "current_form_settings"
                        ),
                        "chunk_profiles_to_rebuild": sum(
                            len(item.get("profiles") or []) for item in prepared_items.values()
                        ),
                        **({} if refresh_mode else {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}),
                        "embedding_model": Path(self.embedder_path).name if self.embedder_path else "",
                        "cpu_threads": max(1, os.cpu_count() or 8),
                        "n_batch": 2048,
                        "n_ubatch": 2048,
                        "n_ctx": 4096,
                    }
                    if refresh_mode:
                        embedding_summary.update(refresh_reset_summary)

                    if total_embedding_chunks:
                        self.store.update_job(
                            job_id, phase="embedding", phase_completed=0,
                            phase_total=total_embedding_chunks, rate_per_second=0.0,
                            elapsed_seconds=0.0, message=f"{embedding_label}: preparing to embed "
                            f"{total_embedding_chunks:,} chunks.", details_json={"mode": mode, **embedding_summary},
                        )
                    else:
                        self.store.update_job(
                            job_id, phase="embedding_skipped", phase_completed=1,
                            phase_total=1, rate_per_second=0.0, elapsed_seconds=0.0,
                            message=("No new chunks need embedding; selected profiles are already indexed."
                                     if prepared_items else "No files were ready for embedding."),
                            details_json={"mode": mode, **embedding_summary},
                        )

                for number, (raw_path, topic_id) in enumerate(plan, 1):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    path = raw_path.resolve()
                    key = str(path)
                    self.store.update_job(
                        job_id, current_item=path.name, completed_items=number - 1,
                        results_json=results,
                        message=f"Processing {path.name} ({number}/{len(plan)}).",
                    )

                    file_start_base = embedding_completed_chunks
                    file_base = file_start_base
                    active_profile_chunk_count = int(prepared_items.get(key, {}).get("chunk_count") or 0)

                    def report(**info: Any) -> None:
                        nonlocal embedding_started, embedding_completed_chunks
                        phase = str(info.pop("phase", "processing"))
                        message = str(info.pop("message", ""))
                        details = info.pop("details", {})
                        self._set_ingestion_operation_phase(job_id, phase, message)
                        allowed = {"phase_completed", "phase_total", "rate_per_second", "elapsed_seconds"}
                        values = {name: value for name, value in info.items() if name in allowed}

                        if mode != "parse" and phase in {"embedding", "vector_commit", "indexed"}:
                            if embedding_started is None:
                                embedding_started = time.perf_counter()
                            local_done = int(values.get("phase_completed") or 0)
                            global_done = min(total_embedding_chunks, file_base + local_done)
                            embedding_completed_chunks = max(embedding_completed_chunks, global_done)
                            elapsed_embedding = max(time.perf_counter() - embedding_started, 1e-6)
                            chunks_per_second = global_done / elapsed_embedding if global_done else 0.0
                            remaining = max(0, total_embedding_chunks - global_done)
                            eta_seconds = remaining / chunks_per_second if chunks_per_second else None
                            local_embedding_seconds = float(details.get("embedding_seconds") or 0.0)
                            local_write_seconds = float(details.get("lancedb_write_seconds") or 0.0)
                            values.update({
                                "phase_completed": global_done,
                                "phase_total": max(total_embedding_chunks, 1),
                                "rate_per_second": chunks_per_second,
                                "elapsed_seconds": elapsed_embedding,
                            })
                            details = {
                                **details,
                                "total_chunks": total_embedding_chunks,
                                "chunks_completed": global_done,
                                "text_characters": total_text_characters,
                                "file_text_characters": prepared_items.get(key, {}).get("text_characters", 0),
                                "file_total_chunks": active_profile_chunk_count,
                                "embedding_scope": embedding_summary.get("embedding_scope"),
                                "embedding_scope_label": embedding_summary.get("embedding_scope_label"),
                                "embedding_file_count": len(plan),
                                "chunk_settings_source": (
                                "saved_per_file_profiles_with_default_fallbacks"
                                if refresh_mode and refresh_options.get("default_profile_paths")
                                else "saved_per_file_profiles" if refresh_mode else "current_form_settings"
                            ),
                                **({} if refresh_mode else {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}),
                                "embedding_seconds": embedding_seconds_total + local_embedding_seconds,
                                "lancedb_write_seconds": write_seconds_total + local_write_seconds,
                                "estimated_remaining_seconds": eta_seconds,
                                "average_embedding_ms": (
                                    (embedding_seconds_total + local_embedding_seconds) * 1000.0 / global_done
                                    if global_done else 0.0
                                ),
                            }

                        self.store.update_job(
                            job_id, phase=phase, message=message or phase,
                            details_json={"mode": mode, **details}, **values,
                        )

                    outcome: dict[str, Any] = {"path": str(path), "name": path.name, "status": "error"}
                    try:
                        if mode == "parse":
                            if path.suffix.lower() != ".pdf":
                                raise ValueError("Parse mode accepts PDF files only.")
                            if key in batch_pdf_errors:
                                raise RuntimeError(batch_pdf_errors[key])
                            text_path = batch_pdf_paths.get(key) or self._convert_pdf(
                                path, progress_callback=report, parser_config=parser_config,
                                cancel_event=cancel_event, force_reparse=True,
                            )
                            _parser_values, _parser_cores, parser_hash = _normalise_parser_config(parser_config)
                            parsed_hash = _sha256_file_cancellable(text_path, cancel_event)
                            with self._jobs_lock:
                                if cancel_event is not None and cancel_event.is_set():
                                    raise KnowledgeJobCancelled("PDF parsing stopped by user.")
                                document_id = self.store.record_parsed_document(
                                    str(path), str(text_path), library_id, topic_id, str(path), parser_hash,
                                    parsed_sha256=parsed_hash,
                                    source_sha256=_sha256_file_cancellable(path, cancel_event),
                                )
                                source_stat = path.stat()
                                text_stat = text_path.stat()
                                self.store.upsert_imported_source(
                                    str(path), _sha256_file_cancellable(path, cancel_event),
                                    "pdf", source_stat.st_size, source_stat.st_mtime_ns,
                                )
                                self.store.upsert_imported_source(
                                    str(text_path), parsed_hash, "txt", text_stat.st_size, text_stat.st_mtime_ns,
                                    str(path),
                                )
                            parsed += 1
                            outcome.update(status="parsed", document_id=document_id, text_path=str(text_path))
                            report(
                                phase="parsed", phase_completed=1, phase_total=1,
                                message=(f"Parsed only: {text_path.name} · "
                                         f"{text_path.stat().st_size / 1024:.1f} KiB TXT created."),
                            )
                        else:
                            if key in preflight_errors:
                                raise RuntimeError(preflight_errors[key])
                            prepared = prepared_items.get(key)
                            if prepared is None:
                                raise RuntimeError("File was not included in embedding preflight.")
                            text_path = Path(prepared["text_path"])
                            source_path = Path(prepared["source_path"])
                            pdf_path = Path(prepared["pdf_path"]) if prepared.get("pdf_path") else None
                            source_type = str(prepared["source_type"])
                            self.store.update_job(
                                job_id, current_item=path.name,
                                message=f"Embedding {path.name} ({number}/{len(plan)}).",
                            )
                            profile_results: list[dict[str, Any]] = []
                            profiles = prepared.get("profiles") or [{
                                "chunk_size": chunk_size, "chunk_overlap": chunk_overlap,
                                "chunk_count": prepared.get("chunk_count", 0),
                            }]
                            file_indexed = False
                            file_unchanged = False
                            for profile_number, profile in enumerate(profiles, 1):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise KnowledgeJobCancelled("Embedding stopped by user.")
                                profile_size = int(profile["chunk_size"])
                                profile_overlap = int(profile["chunk_overlap"])
                                active_profile_chunk_count = int(profile.get("chunk_count") or 0)
                                file_base = embedding_completed_chunks
                                self.store.update_job(
                                    job_id, current_item=path.name,
                                    message=(
                                        f"Embedding {path.name} · chunk profile "
                                        f"{profile_number}/{len(profiles)} "
                                        f"({profile_size:,}/{profile_overlap:,})."
                                    ),
                                )
                                result = self._index_text(
                                    text_path, source_path=source_path, source_type=source_type,
                                    library_id=library_id, topic_id=topic_id, pdf_path=pdf_path,
                                    progress_callback=report, cancel_event=cancel_event,
                                    chunk_size=profile_size, chunk_overlap=profile_overlap,
                                    force_reindex=True, add_reference=not refresh_mode,
                                )
                                profile_results.append({
                                    "chunk_size": profile_size,
                                    "chunk_overlap": profile_overlap,
                                    "status": result.get("status"),
                                    "document_id": result.get("document_id"),
                                    "chunks": int(result.get("chunks") or 0),
                                })
                                if result["status"] == "indexed":
                                    file_indexed = True
                                    embedding_completed_chunks = min(
                                        total_embedding_chunks, file_base + int(result.get("chunks") or 0)
                                    )
                                    latest_details = (self.store.get_job(job_id) or {}).get("details", {})
                                    embedding_seconds_total = float(
                                        latest_details.get("embedding_seconds") or embedding_seconds_total
                                    )
                                    write_seconds_total = float(
                                        latest_details.get("lancedb_write_seconds") or write_seconds_total
                                    )
                                elif result["status"] == "unchanged":
                                    file_unchanged = True
                                    anticipated = int(result.get("chunks") or 0)
                                    total_embedding_chunks = max(
                                        embedding_completed_chunks, total_embedding_chunks - anticipated
                                    )
                                    skipped_existing_chunks += anticipated
                                    embedding_summary["total_chunks"] = total_embedding_chunks
                                    embedding_summary["chunks_skipped_existing"] = skipped_existing_chunks
                                    embedding_completed_chunks = min(
                                        total_embedding_chunks, embedding_completed_chunks
                                    )
                                if result.get("vector_cleanup_pending") and not result.get("vector_cleanup_queued"):
                                    report(
                                        phase="warning", phase_completed=1, phase_total=1,
                                        message=(
                                            f"WARNING: {path.name} was indexed successfully, but obsolete "
                                            "vector rows could not be deleted and the cleanup retry could not "
                                            "be saved. Run vector maintenance after resolving the storage error."
                                        ),
                                        details={
                                            "document_id": result.get("document_id"),
                                            "vector_cleanup_pending": True,
                                            "vector_cleanup_queued": False,
                                        },
                                    )
                            if file_indexed:
                                indexed += 1
                            elif file_unchanged:
                                unchanged += 1
                            final_status = "indexed" if file_indexed else "unchanged"
                            outcome.update(
                                status=final_status, document_id=profile_results[-1].get("document_id")
                                if profile_results else None,
                                chunks=sum(int(item.get("chunks") or 0) for item in profile_results),
                                chunk_profiles=profile_results, text_path=str(text_path),
                            )
                            if result.get("vector_cleanup_pending") and not result.get("vector_cleanup_queued"):
                                report(
                                    phase="warning", phase_completed=1, phase_total=1,
                                    message=(
                                        f"WARNING: {path.name} was indexed successfully, but obsolete "
                                        "vector rows could not be deleted and the cleanup retry could not "
                                        "be saved. Run vector maintenance after resolving the storage error."
                                    ),
                                    details={
                                        "document_id": result.get("document_id"),
                                        "vector_cleanup_pending": True,
                                        "vector_cleanup_queued": False,
                                    },
                                )
                    except KnowledgeJobCancelled as exc:
                        outcome.update(status="cancelled", error=str(exc))
                        results.append(outcome)
                        self.store.update_job(job_id, results_json=results, message=str(exc))
                        break
                    except Exception as exc:
                        if mode != "parse":
                            failed_item = prepared_items.get(key)
                            if failed_item and failed_item.get("needs_embedding"):
                                expected_file_chunks = int(failed_item.get("chunk_count") or 0)
                                # A refresh can complete earlier profiles for this file before a later
                                # profile fails. Keep those committed profiles in progress accounting.
                                if refresh_mode:
                                    completed_for_file = max(0, embedding_completed_chunks - file_start_base)
                                    remaining_for_file = max(0, expected_file_chunks - completed_for_file)
                                    total_embedding_chunks = max(
                                        embedding_completed_chunks, total_embedding_chunks - remaining_for_file
                                    )
                                else:
                                    # A normal single-profile index rolls back all chunks on error.
                                    embedding_completed_chunks = file_start_base
                                    total_embedding_chunks = max(
                                        file_start_base, total_embedding_chunks - expected_file_chunks
                                    )
                                embedding_summary["total_chunks"] = total_embedding_chunks
                                if total_embedding_chunks:
                                    self.store.update_job(
                                        job_id, phase="embedding",
                                        phase_completed=embedding_completed_chunks,
                                        phase_total=total_embedding_chunks,
                                        details_json={"mode": mode, **embedding_summary},
                                    )
                        errors.append(f"{path}: {type(exc).__name__}: {exc}")
                        outcome.update(status="error", error=f"{type(exc).__name__}: {exc}")
                        report(
                            phase="error", phase_completed=1, phase_total=1,
                            message=f"ERROR: {path.name} · {type(exc).__name__}: {exc}",
                        )
                    results.append(outcome)
                    self.store.update_job(
                        job_id, completed_items=number, errors_json=errors,
                        results_json=results,
                    )

            cancelled = bool(cancel_event is not None and cancel_event.is_set())
            if refresh_mode and not cancelled and not errors:
                removed_profiles = self.store.delete_stale_index_profiles(embedding_model)
                embedding_summary["superseded_profiles_removed"] = removed_profiles
                embedding_summary["refresh_complete"] = True
            elif refresh_mode:
                embedding_summary["refresh_complete"] = False
                embedding_summary["refresh_incomplete_note"] = (
                    "The old vector index was replaced. Run Refresh all documents again to complete the rebuild."
                )
            self._finalize_ingestion_success(
                job_id=job_id, mode=mode, parsed=parsed, indexed=indexed, unchanged=unchanged,
                errors=errors, embedding_summary=embedding_summary,
                embedding_completed_chunks=embedding_completed_chunks, embedding_started=embedding_started,
                embedding_seconds_total=embedding_seconds_total, write_seconds_total=write_seconds_total,
                total_embedding_chunks=total_embedding_chunks, results=results, plan=plan,
                total_started=total_started, cancelled=cancelled, cancel_event=cancel_event,
            )
        except Exception as exc:
            self._finalize_ingestion_failure(
                exc, job_id=job_id, mode=mode, errors=errors, results=results, plan=plan,
                embedding_summary=embedding_summary, embedding_completed_chunks=embedding_completed_chunks,
                total_started=total_started, cancel_event=cancel_event,
            )

    def _finalize_ingestion_success(
        self, *, job_id: str, mode: str, parsed: int, indexed: int, unchanged: int,
        errors: list[str], embedding_summary: dict[str, Any], embedding_completed_chunks: int,
        embedding_started: float | None, embedding_seconds_total: float, write_seconds_total: float,
        total_embedding_chunks: int, results: list[dict[str, Any]],
        plan: list[tuple[Path, str | None]], total_started: float, cancelled: bool,
        cancel_event: threading.Event | None,
    ) -> None:
        """Persist a successful or cooperatively cancelled ingestion summary."""
        elapsed = time.perf_counter() - total_started
        cancelled = bool(cancel_event is not None and cancel_event.is_set())
        final_message = (
            f"Stopped {mode.replace('_', ' ')}: {parsed} parsed · {indexed} embedded · "
            f"{unchanged} unchanged/skipped · {len(errors)} errors · {elapsed:.1f}s."
            if cancelled else
            f"Finished {mode.replace('_', ' ')}: {parsed} parsed · {indexed} embedded · "
            f"{unchanged} unchanged/skipped · {len(errors)} errors · {elapsed:.1f}s."
        )
        completed_count = len(results)
        final_details = {
            "mode": mode, "parsed": parsed, "embedded": indexed, "unchanged": unchanged,
            **embedding_summary,
            "chunks_completed": embedding_completed_chunks,
        }
        if embedding_started is not None:
            embedding_elapsed = max(time.perf_counter() - embedding_started, 1e-6)
            final_details.update({
                "chunks_completed": embedding_completed_chunks,
                "embedding_elapsed_seconds": embedding_elapsed,
                "embedding_rate_chunks_per_second": embedding_completed_chunks / embedding_elapsed,
                "embedding_seconds": embedding_seconds_total,
                "lancedb_write_seconds": write_seconds_total,
                "average_embedding_ms": (
                    embedding_seconds_total * 1000.0 / embedding_completed_chunks
                    if embedding_completed_chunks else 0.0
                ),
                "estimated_remaining_seconds": 0.0 if embedding_completed_chunks >= total_embedding_chunks else None,
            })
        self.store.update_job(
            job_id, status="cancelled" if cancelled else ("completed_with_errors" if errors else "completed"),
            completed_items=completed_count,
            phase="cancelled" if cancelled else "completed",
            phase_completed=completed_count, phase_total=len(plan),
            elapsed_seconds=elapsed, message=final_message,
            errors_json=errors, results_json=results, details_json=final_details,
        )
        ann_result = None
        if indexed and not cancelled:
            try:
                ann_result = self.ensure_ann_index()
            except Exception as exc:
                logging.getLogger("backend.knowledge_ingestion").warning(
                    "Ingestion completed but ANN index creation was skipped: %s: %s",
                    type(exc).__name__, exc,
                )
        if ann_result is not None:
            final_details["ann_index"] = ann_result
            self.store.update_job(job_id, details_json=final_details)

    def _finalize_ingestion_failure(
        self, exc: Exception, *, job_id: str, mode: str, errors: list[str],
        results: list[dict[str, Any]], plan: list[tuple[Path, str | None]],
        embedding_summary: dict[str, Any], embedding_completed_chunks: int,
        total_started: float, cancel_event: threading.Event | None,
    ) -> None:
        """Persist a failed or cancelled ingestion job using the existing status contract."""
        if isinstance(exc, KnowledgeJobCancelled) or (cancel_event is not None and cancel_event.is_set()):
            self.store.update_job(
                job_id, status="cancelled", completed_items=len(results), phase="cancelled",
                phase_completed=len(results), phase_total=len(plan), message=str(exc) or "Ingestion stopped.",
                errors_json=errors, results_json=results,
                elapsed_seconds=time.perf_counter() - total_started,
                details_json={"mode": mode, **embedding_summary,
                              "chunks_completed": embedding_completed_chunks},
            )
        else:
            errors.append(f"Job failed: {type(exc).__name__}: {exc}")
            self.store.update_job(
                job_id, status="failed", completed_items=len(plan), phase="failed",
                message=str(exc), errors_json=errors, results_json=results,
                elapsed_seconds=time.perf_counter() - total_started,
                details_json={"mode": mode, **embedding_summary},
            )
