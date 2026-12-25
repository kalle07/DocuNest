"""Ingestion job submission, cancellation and shutdown lifecycle."""

from __future__ import annotations
import logging
import queue
import threading
from pathlib import Path
from typing import Any
from ..gpu_lifecycle import GPU_LIFECYCLE_LOCK
from ..knowledge_common import (
    DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, MAX_SNIPPET_SIZE,
    KnowledgeDuplicateFilenameError, _normalise_parser_config,
)

class IngestionJobsMixin:
    """Ingestion job submission, cancellation and shutdown lifecycle."""

    def start_ingestion(
        self, paths: list[str], library_id: str, topic_id: str | None = None,
        mode: str = "parse_and_embed", exclude_paths: list[str] | None = None,
        parser_config: dict[str, Any] | None = None, chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_OVERLAP,
        operation_context: tuple[Any, str] | None = None,
    ) -> str:
        # Prevent a library switch between model validation and queue insertion.
        # The worker also takes index_lock before using the model/vector database.
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock:
            return self._start_ingestion_locked(
                paths, library_id, topic_id, mode, exclude_paths, parser_config,
                chunk_size, chunk_overlap, operation_context,
            )

    def start_refresh_all_documents(
        self, library_id: str, parser_config: dict[str, Any] | None = None,
        operation_context: tuple[Any, str] | None = None,
    ) -> str:
        """Queue a full refresh for the selected library's assigned embedder.

        The operation covers all libraries sharing that embedder database,
        preserves saved per-document chunk profiles, and silently uses the
        standard chunk defaults when an indexed document has no valid profile.
        """
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock:
            if operation_context is not None:
                operation_context[0].raise_if_cancelled(operation_context[1])
            with self._jobs_lock:
                if self._active_ingestion_job_id or not self._ingestion_queue.empty():
                    raise RuntimeError(
                        "Wait until the current ingestion job and queue are empty before refreshing all documents."
                    )

            library = self.store.get_library(library_id)
            if library is None:
                raise KeyError("Library not found.")

            if getattr(self, "registry_enabled", False):
                embedder_id = str(library.get("embedder_id") or "").strip()
                if not embedder_id:
                    raise ValueError("The selected library has no assigned embedder.")
                self.ensure_library_active(library_id)
            else:
                if self.embedder is None:
                    raise RuntimeError("Load the library's embedder before refreshing its documents.")
                embedder_id = str(
                    self.embedder_identity or self._model_identity(self.embedder_path)
                )

            if self.embedder is None or str(self.embedder_identity or "") != embedder_id:
                raise RuntimeError(
                    "The selected library's actual embedder is not loaded. Activate that library and retry."
                )

            documents = self.store.list_documents_for_embedder_refresh(
                embedder_id,
                fallback_library_id=(None if getattr(self, "registry_enabled", False) else library_id),
            )
            if not documents:
                raise ValueError("There are no documents indexed with this library's assigned embedder.")

            paths: list[str] = []
            profiles_by_path: dict[str, list[dict[str, int]]] = {}
            missing_sources: list[str] = []
            skipped_unindexed_documents: list[str] = []
            default_profile_paths: list[str] = []
            for document in documents:
                source_path = Path(str(document.get("source_path") or "")).expanduser().resolve()
                if source_path.suffix.lower() not in {".pdf", ".txt"} or not source_path.is_file():
                    missing_sources.append(source_path.name or str(document.get("source_path") or "(unknown source)"))
                    continue
                profiles = document.get("refresh_chunk_profiles") or []
                if not profiles and str(document.get("active_embedding_model") or "") != embedder_id:
                    # Parsed-only sources are not part of this embedder's vector
                    # database. Only documents that were previously indexed by
                    # this embedder participate in its full refresh.
                    skipped_unindexed_documents.append(source_path.name)
                    continue
                validated_profiles: list[dict[str, int]] = []
                for profile in profiles:
                    try:
                        chunk_size = int(profile["chunk_size"])
                        chunk_overlap = int(profile["chunk_overlap"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
                        continue
                    pair = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
                    if pair not in validated_profiles:
                        validated_profiles.append(pair)
                if not validated_profiles:
                    # Legacy or damaged metadata may not contain per-file chunk
                    # settings. Refresh still rebuilds these indexed documents
                    # silently using the application's standard defaults.
                    validated_profiles = [{
                        "chunk_size": DEFAULT_CHUNK_SIZE,
                        "chunk_overlap": DEFAULT_OVERLAP,
                    }]
                    default_profile_paths.append(str(source_path).casefold())
                path_key = str(source_path).casefold()
                profiles_by_path[path_key] = validated_profiles
                paths.append(str(source_path))

            if missing_sources:
                preview = ", ".join(missing_sources[:8])
                suffix = "…" if len(missing_sources) > 8 else ""
                raise ValueError(
                    "Refresh was not started because source files are missing or unsupported: "
                    f"{preview}{suffix}. Restore or remove those documents first."
                )
            if not paths or len(profiles_by_path) != len(paths):
                skipped_note = (
                    f" {len(skipped_unindexed_documents)} parsed-only/unindexed source(s) were excluded."
                    if skipped_unindexed_documents else ""
                )
                raise ValueError(
                    "There are no complete indexed document profiles for this library's assigned embedder."
                    + skipped_note
                )

            refresh_options = {
                "enabled": True,
                "embedder_id": embedder_id,
                "chunk_profiles_by_path": profiles_by_path,
                "default_profile_paths": default_profile_paths,
                "default_chunk_size": DEFAULT_CHUNK_SIZE,
                "default_chunk_overlap": DEFAULT_OVERLAP,
                "force_reparse": True,
                "rebuild_vector_table": True,
                "preserve_library_placements": True,
                "skipped_unindexed_document_count": len(skipped_unindexed_documents),
            }
            return self._start_ingestion_locked(
                paths, library_id, None, "parse_and_embed", None, parser_config,
                DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, operation_context, refresh_options,
            )

    def _start_ingestion_locked(
        self, paths: list[str], library_id: str, topic_id: str | None = None,
        mode: str = "parse_and_embed", exclude_paths: list[str] | None = None,
        parser_config: dict[str, Any] | None = None, chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_OVERLAP,
        operation_context: tuple[Any, str] | None = None,
        refresh_options: dict[str, Any] | None = None,
    ) -> str:
        operation_registry = None
        operation_id = None
        if operation_context is not None:
            operation_registry, operation_id = operation_context
            operation_registry.raise_if_cancelled(operation_id)
        mode = str(mode or "parse_and_embed").strip().lower().replace(" ", "_")
        if mode not in {"parse_and_embed", "parse", "embed"}:
            raise ValueError("Mode must be parse_and_embed, parse, or embed.")
        with self._jobs_lock:
            if self._ingestion_shutdown:
                raise RuntimeError("The application is shutting down; new ingestion jobs are not accepted.")
        # Parsing is a document conversion operation only. It must remain
        # available without an embedding model and must never trigger profile
        # activation or native model allocation.
        if mode in {"parse_and_embed", "embed"} and getattr(self, "registry_enabled", False):
            self.ensure_library_active(library_id)
        if mode in {"parse_and_embed", "embed"} and self.embedder is None:
            raise RuntimeError("Activate a library with a registered embedder before embedding TXT files.")
        refresh_mode = bool(refresh_options and refresh_options.get("enabled"))
        tree = self.store.get_library_tree(library_id)
        if topic_id:
            all_topics = self._flatten_topics(tree["topics"])
            if topic_id not in {item["id"] for item in all_topics}:
                raise KeyError("Target topic does not belong to the selected library.")
        plan = (
            [(Path(path).expanduser().resolve(), None) for path in paths]
            if refresh_mode else self._build_ingestion_plan(paths, library_id, topic_id, mode, exclude_paths)
        )
        if operation_context is not None:
            operation_registry.raise_if_cancelled(operation_id)
        # Embed mode resolves PDFs to existing sibling TXT files in the worker;
        # it never invokes the PDF parser.
        if not plan:
            expected = "PDF files" if mode == "parse" else "PDF/TXT files"
            raise ValueError(f"No eligible {expected} were selected for {mode.replace('_', ' ')}.")
        filename_conflicts = [] if refresh_mode else self.store.find_topic_filename_conflicts(library_id, plan)
        if operation_context is not None:
            operation_registry.raise_if_cancelled(operation_id)
        if filename_conflicts:
            raise KnowledgeDuplicateFilenameError(filename_conflicts)
        if not refresh_mode and (chunk_size < 1 or chunk_size > MAX_SNIPPET_SIZE
                or chunk_overlap < 0 or chunk_overlap >= chunk_size):
            raise ValueError(
                f"Chunk size must be 1–{MAX_SNIPPET_SIZE:,} and overlap must be "
                "smaller than chunk size."
            )
        if not refresh_mode:
            self.store.set_setting("chunk_size", chunk_size)
            self.store.set_setting("chunk_overlap", chunk_overlap)
        parser_values, parser_cores, parser_hash = _normalise_parser_config(parser_config)
        parser_payload = {**parser_values, "cores": parser_cores, "_config_hash": parser_hash}
        cancel_event = threading.Event()
        if operation_context is not None:
            # Bind before creating the durable queue record. A Stop during
            # preflight is transferred to this event; if it already won, do
            # not create an orphan job at all.
            operation_registry.bind_cancel_event(operation_id, cancel_event)
            operation_registry.raise_if_cancelled(operation_id)
        job_id = self.store.create_job(len(plan))
        job_details = {"mode": mode, "parser_config": parser_payload}
        if refresh_mode:
            profile_count = sum(
                len(profiles) for profiles in refresh_options.get("chunk_profiles_by_path", {}).values()
            )
            job_details.update({
                "refresh_all": True,
                "embedder_id": refresh_options.get("embedder_id"),
                "chunk_settings_source": (
                    "saved_per_file_profiles_with_default_fallbacks"
                    if refresh_options.get("default_profile_paths") else "saved_per_file_profiles"
                ),
                "chunk_profiles_to_rebuild": profile_count,
                "default_chunk_profile_documents": len(refresh_options.get("default_profile_paths") or []),
                **({
                    "default_chunk_size": DEFAULT_CHUNK_SIZE,
                    "default_chunk_overlap": DEFAULT_OVERLAP,
                } if refresh_options.get("default_profile_paths") else {}),
                "vector_table_rebuild": True,
                "unindexed_documents_skipped": int(
                    refresh_options.get("skipped_unindexed_document_count") or 0
                ),
            })
        else:
            job_details.update({"chunk_size": chunk_size, "chunk_overlap": chunk_overlap})
        self.store.update_job(job_id, details_json=job_details)
        queued_job = (
            (job_id, plan, library_id, mode, parser_payload, cancel_event, chunk_size, chunk_overlap,
             refresh_options)
            if refresh_mode else
            (job_id, plan, library_id, mode, parser_payload, cancel_event, chunk_size, chunk_overlap)
        )
        if operation_context is not None:
            operation_registry.set_phase(
                operation_id, "ingestion_queued",
                message=f"Ingestion job {job_id} queued.",
            )
        with self._jobs_lock:
            if self._ingestion_shutdown:
                self.store.update_job(
                    job_id, status="failed", phase="failed",
                    message="Application is shutting down; ingestion job was not queued.",
                )
                raise RuntimeError("The application is shutting down; new ingestion jobs are not accepted.")
            if self._bulk_unload_in_progress:
                self.store.update_job(
                    job_id, status="failed", phase="failed",
                    message="Model unload is in progress; ingestion job was not queued.",
                )
                raise RuntimeError(
                    "Model unload is in progress. Retry the ingestion job after models have been unloaded."
                )
            self._job_cancel_events[job_id] = cancel_event
            if operation_context is not None:
                self._job_operation_contexts[job_id] = operation_context
                self._operation_job_ids[operation_id] = job_id
                while len(self._operation_job_ids) > 128:
                    removable_operation_id = None
                    for candidate_id in self._operation_job_ids:
                        try:
                            candidate = operation_registry.get(candidate_id)
                        except Exception:
                            removable_operation_id = candidate_id
                            break
                        if candidate.terminal:
                            removable_operation_id = candidate_id
                            break
                    if removable_operation_id is None:
                        # Never evict a running job: it still needs a stable
                        # operation->job route for recovery and Stop.
                        break
                    self._operation_job_ids.pop(removable_operation_id, None)
            if cancel_event.is_set():
                self.store.update_job(
                    job_id, status="cancelled", phase="cancelled",
                    message="Ingestion cancelled before processing started.",
                )
            else:
                self._ingestion_queue.put(queued_job)
                self._ensure_ingestion_worker_locked()
        if cancel_event.is_set() and operation_context is not None:
            operation_registry.finish(
                operation_id, outcome="completed",
                message="Ingestion cancelled before processing started.",
            )
            with self._jobs_lock:
                self._job_operation_contexts.pop(job_id, None)
                self._job_cancel_events.pop(job_id, None)
        return job_id

    def shutdown_ingestion(self, timeout: float = 120.0) -> bool:
        """Stop accepting jobs, cancel pending work, and join the active worker."""
        drained_operation_contexts: list[tuple[Any, str]] = []
        with self._jobs_lock:
            self._ingestion_shutdown = True
            for job_id, event in list(self._job_cancel_events.items()):
                operation_context = self._job_operation_contexts.get(job_id)
                if operation_context is not None:
                    registry, operation_id = operation_context
                    registry.request_cancel(operation_id)
                else:
                    event.set()
                job = self.store.get_job(job_id)
                if not job or job.get("status") in {
                    "completed", "completed_with_errors", "failed", "cancelled", "interrupted",
                }:
                    continue
                if job.get("status") == "queued":
                    self.store.update_job(
                        job_id, status="cancelled", phase="cancelled",
                        message="Queued ingestion cancelled because the application is shutting down.",
                    )
                else:
                    self.store.update_job(
                        job_id, status="cancelling",
                        message="Application shutdown requested; finishing the current page or chunk.",
                    )

            # Drain jobs which have not yet been claimed by the worker. A job
            # already taken from the queue is protected by _jobs_lock above.
            while True:
                try:
                    pending = self._ingestion_queue.get_nowait()
                except queue.Empty:
                    break
                if pending is not None:
                    pending_id = str(pending[0])
                    self._job_cancel_events.pop(pending_id, None)
                    operation_context = self._job_operation_contexts.pop(pending_id, None)
                    if operation_context is not None:
                        drained_operation_contexts.append(operation_context)
                self._ingestion_queue.task_done()

            worker = self._ingestion_worker_thread
            active_job_id = self._active_ingestion_job_id
            if (worker is not None and worker.is_alive()
                    and not self._ingestion_sentinel_enqueued):
                self._ingestion_sentinel_enqueued = True
                self._ingestion_queue.put(None)

        for registry, operation_id in dict.fromkeys(drained_operation_contexts):
            try:
                registry.request_cancel(operation_id)
                registry.finish(
                    operation_id, outcome="completed",
                    message="Queued ingestion cancelled because the application is shutting down.",
                )
            except Exception:
                logging.getLogger(__name__).exception(
                    "Could not finalize queued ingestion operation %s during shutdown.", operation_id
                )

        if worker is None or worker is threading.current_thread():
            return True
        worker.join(timeout=max(0.0, float(timeout)))
        stopped = not worker.is_alive()
        if stopped and active_job_id:
            # Finalize the active record after the join as a last line of defense
            # against a worker implementation returning during the cancelling
            # transition without persisting its own terminal state.
            active_job = self.store.get_job(active_job_id)
            if active_job and active_job.get("status") in {"running", "cancelling"}:
                self.store.update_job(
                    active_job_id, status="cancelled", phase="cancelled",
                    message="Ingestion cancelled because the application is shutting down.",
                )
        if not stopped:
            logging.getLogger(__name__).warning(
                "Ingestion worker did not stop within %.1f seconds; model/database close will wait for its lock release.",
                timeout,
            )
        return stopped

    def cancel_ingestion(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued job immediately or stop the active job cooperatively."""
        operation_context = None
        queued = False
        with self._jobs_lock:
            event = self._job_cancel_events.get(job_id)
            job = self.store.get_job(job_id)
            if job is None:
                raise KeyError("Ingestion job not found.")
            if event is None or job.get("status") in {"completed", "completed_with_errors", "failed", "cancelled"}:
                return {"cancelled": job.get("status") == "cancelled", "status": job.get("status")}
            operation_context = self._job_operation_contexts.get(job_id)
            if operation_context is not None:
                registry, operation_id = operation_context
                registry.request_cancel(operation_id)
            else:
                event.set()
            if job.get("status") == "queued":
                self.store.update_job(
                    job_id, status="cancelled", phase="cancelled",
                    message="Queued ingestion cancelled before processing started.",
                )
                queued = True
                result = {"cancelled": True, "status": "cancelled", "job_id": job_id}
            else:
                self.store.update_job(
                    job_id, status="cancelling",
                    message="Stop requested; finishing the current page task or embedding chunk…",
                )
                result = {"cancelled": True, "status": "cancelling", "job_id": job_id}
        if queued and operation_context is not None:
            registry, operation_id = operation_context
            registry.finish(
                operation_id, outcome="completed",
                message="Queued ingestion cancelled before processing started.",
            )
        return result

    def cancel_ingestion_by_operation(
        self, operation_id: str, registry: Any | None = None
    ) -> dict[str, Any]:
        """Cancel the ingestion job owned by a shared operation ID."""
        with self._jobs_lock:
            job_id = self._operation_job_ids.get(str(operation_id))
            if job_id is not None:
                # Re-entrant lock acquisition is intentional: cancel_ingestion
                # updates the durable job and signals the bound worker event
                # under the same lock used by per-document index activation.
                return self.cancel_ingestion(job_id)
            if registry is not None:
                registry.request_cancel(str(operation_id))
                operation = registry.finish(
                    str(operation_id), outcome="completed",
                    message="Ingestion cancelled before the queue job was created.",
                )
                return {
                    "cancelled": operation.cancel_requested or operation.status == "cancelled",
                    "status": operation.status,
                    "operation_id": operation_id,
                }
        return {"cancelled": False, "status": "not_found", "operation_id": operation_id}

    def get_ingestion_job_for_operation(self, operation_id: str) -> dict[str, Any] | None:
        """Resolve a job after the browser loses the ingestion submission response."""
        with self._jobs_lock:
            job_id = self._operation_job_ids.get(str(operation_id))
        return self.store.get_job(job_id) if job_id else None
