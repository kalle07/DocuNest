"""Knowledge service composed from focused lifecycle, vector, ingestion and retrieval modules."""

from __future__ import annotations

import hashlib
import json
import queue
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from .knowledge_common import LANCEDB_PATH
from .model_paths import KNOWLEDGE_MODELS_DIR, find_model_file
from .embedder_registry import build_embedder_identity
from .concurrency import ReadWriteLock
from .knowledge_store import KnowledgeStore
from .knowledge_models import KnowledgeModelMixin
from .knowledge_vectors import KnowledgeVectorMixin
from .knowledge_ingestion import KnowledgeIngestionMixin
from .knowledge_retrieval import KnowledgeRetrievalMixin
from .gpu_lifecycle import GPU_LIFECYCLE_LOCK
from .operations import OperationCancelledError


class KnowledgeService(
    KnowledgeModelMixin, KnowledgeVectorMixin, KnowledgeIngestionMixin, KnowledgeRetrievalMixin
):
    """Model lifecycle, safe indexing, retrieval and RAG prompt assembly."""

    def __init__(self, store: KnowledgeStore | None = None, vector_path: Path | str = LANCEDB_PATH) -> None:
        # Production instances use the embedder registry. Explicitly injected
        # stores remain isolated for tests and integrations that provide their
        # own storage location.
        self.registry_enabled = store is None
        self.store = store or KnowledgeStore()
        self.vector_path = Path(vector_path)
        self.pending_embedder_id: str | None = None
        self.active_embedder_id: str | None = None
        self.active_library_id: str | None = None
        self.embedding_config: dict[str, Any] = {}
        self.embedder: Any = None
        self.embedder_path: str | None = None
        self.embedder_identity: str | None = None
        self.embedder_dimension: int | None = None
        self.embedder_gpu_layers: int | None = None
        self.embedder_requested_gpu_layers: int | None = None
        self.reranker: Any = None
        self.reranker_path: str | None = None
        self.reranker_name: str | None = None
        self._knowledge_model_name_cache: dict[str, str] = {}
        self.reranker_gpu_layers: int | None = None
        self.reranker_requested_gpu_layers: int | None = None
        self.embedder_lock = threading.RLock()
        self.reranker_lock = threading.RLock()
        # Re-entrant because lifecycle operations hold this lock while calling
        # the same service's model replacement methods.
        self.index_lock = threading.RLock()
        # Keep the active library, loaded embedder and vector DB paired across
        # an entire retrieval or ingestion operation while allowing the reranker
        # to retain its independent lifecycle.
        self.library_switch_lock = threading.RLock()
        # Protect LanceDB reads from concurrent deletion, compaction and index rebuilds.
        self.vector_access_lock = ReadWriteLock()
        self._jobs_lock = threading.RLock()
        self._ingestion_queue: queue.Queue[tuple[Any, ...] | None] = queue.Queue()
        self._ingestion_worker_thread: threading.Thread | None = None
        self._job_cancel_events: dict[str, threading.Event] = {}
        # Browser operation IDs are bridged to the persistent ingestion job
        # queue.  Keep the operation->job lookup for the bounded operation
        # history window so a lost POST response can still recover job status.
        self._job_operation_contexts: dict[str, tuple[Any, str]] = {}
        self._operation_job_ids: dict[str, str] = {}
        self._active_ingestion_job_id: str | None = None
        # Set by the desktop Unload Models operation. New ingestion jobs are
        # rejected while already queued work drains and native models unload.
        self._bulk_unload_in_progress = False
        self._ingestion_shutdown = False
        self._ingestion_sentinel_enqueued = False
        self.recovered_ingestion_jobs = self.store.recover_interrupted_jobs()
        self._vector_db_lock = threading.RLock()
        self._vector_db_connection: Any = None
        self._chunks_table: Any = None
        self._vector_db_loaded_at_startup = (
            False if self.registry_enabled else self._open_existing_vector_db()
        )
        self.startup_model_status: dict[str, dict[str, Any]] = {
            "embedder": {"status": "pending", "message": "Waiting for startup model restoration."},
            "reranker": {"status": "pending", "message": "Waiting for startup model restoration."},
        }
        self._startup_models_lock = threading.RLock()
        if self.registry_enabled:
            self.active_embedder_id = self.store._parse_setting(
                self.store.settings().get("active_embedder_id")
            )
            self.active_library_id = self.store._parse_setting(
                self.store.settings().get("active_library_id")
            )
            if self.active_embedder_id:
                registered = self.store.get_embedder(str(self.active_embedder_id))
                if registered:
                    self.embedding_config = dict(registered.get("config") or {})
                    if registered.get("embedding_dimension"):
                        self.embedder_dimension = int(registered["embedding_dimension"])
                    self.vector_path = self._vector_path_for_embedder(registered)
                    self._vector_db_loaded_at_startup = self._open_existing_vector_db()

    def register_embedder(
        self, model_path: str, embedding_config: dict[str, Any] | None = None, *,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
        operation_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Register a GGUF by its verified content SHA-256 and embedding configuration."""
        if not self.registry_enabled:
            raise RuntimeError("The embedder registry is available only on the application-managed store.")
        if callable(operation_check):
            operation_check()
        resolved_path = Path(model_path).expanduser().resolve(strict=True)
        if not resolved_path.is_file() or resolved_path.suffix.casefold() != ".gguf":
            raise ValueError("The embedder must be an existing GGUF file.")

        # Register by verified content SHA-256 + vector-affecting configuration,
        # never by filename alone. Two different GGUF files can share a name;
        # they must not share an embedding database.
        record = build_embedder_identity(
            resolved_path,
            embedding_config=embedding_config,
            cancel_check=operation_check,
            progress_callback=operation_progress,
        )
        if callable(operation_check):
            operation_check()
        result: dict[str, Any] = {}

        def persist_registration() -> None:
            registered = self.store.register_embedder(record)
            self.pending_embedder_id = str(registered["id"])
            result.update(registered)

        if callable(operation_commit):
            if not operation_commit(persist_registration):
                raise OperationCancelledError("Embedder registration was cancelled before it could be saved.")
        else:
            persist_registration()
        try:
            from .model_locations import remember_model_location

            remember_model_location("embedder", str(resolved_path))
        except (OSError, RuntimeError, ValueError, KeyError):
            import logging

            logging.getLogger("invenlens.models").exception(
                "Could not remember the selected embedding-model location."
            )
        return {key: value for key, value in result.items() if key != "metadata"}

    def list_embedders(self) -> list[dict[str, Any]]:
        return self.store.list_embedders()

    def embedder_unregistration_preview(self, embedder_id: str) -> dict[str, Any]:
        """Describe the profile and all data that would be removed."""
        if not self.registry_enabled:
            raise RuntimeError("The embedder registry is available only on the application-managed store.")
        preview = self.store.preview_embedder_unregistration(str(embedder_id))
        database_root = (self.store.path.parent / "embedders").resolve()
        profile_directory = self._embedder_database_directory(preview["database_name"], database_root)
        size_bytes = 0
        file_count = 0
        latest_mtime_ns = 0
        if profile_directory.is_dir():
            for item in profile_directory.rglob("*"):
                try:
                    if item.is_file() and not item.is_symlink():
                        item_stat = item.stat()
                        size_bytes += item_stat.st_size
                        file_count += 1
                        latest_mtime_ns = max(latest_mtime_ns, item_stat.st_mtime_ns)
                except OSError:
                    continue
        store_scope_token = str(preview.pop("_confirmation_scope_token", ""))
        token_payload = {
            "store_scope": store_scope_token,
            "database_name": str(preview["database_name"]),
            "database_size_bytes": size_bytes,
            "database_file_count": file_count,
            "database_latest_mtime_ns": latest_mtime_ns,
        }
        preview["confirmation_token"] = hashlib.sha256(
            json.dumps(token_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        preview["database_path"] = str(profile_directory)
        preview["database_size_bytes"] = size_bytes
        preview["is_active"] = bool(
            self.active_embedder_id == embedder_id
            or self.embedder_identity == embedder_id
            or self.vector_path.resolve() == (profile_directory / "vectors.lancedb").resolve()
        )
        with self._jobs_lock:
            preview["ingestion_busy"] = bool(
                self._active_ingestion_job_id or not self._ingestion_queue.empty()
            )
        return preview

    def _embedder_database_directory(self, database_name: str, database_root: Path | None = None) -> Path:
        """Resolve an embedder directory and reject path traversal/corrupt registry values."""
        root = (database_root or (self.store.path.parent / "embedders")).expanduser().resolve()
        name = str(database_name or "").strip()
        if (
            not name
            or "/" in name
            or "\\" in name
            or Path(name).name != name
            or name in {".", ".."}
        ):
            raise ValueError("The registered embedder database name is invalid; refusing deletion.")
        unresolved = root / name
        if unresolved.is_symlink():
            raise ValueError("The registered embedder database directory cannot be a symbolic link.")
        candidate = unresolved.resolve()
        if candidate.parent != root or candidate == root or not candidate.is_relative_to(root):
            raise ValueError("The registered embedder database path is outside the Knowledge storage directory.")
        return candidate

    def unregister_embedder(
        self, embedder_id: str, *, confirm: bool = False,
        confirmation_token: str | None = None,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> dict[str, Any]:
        """Unload and permanently delete one embedder's registration and database."""
        if not self.registry_enabled:
            raise RuntimeError("The embedder registry is available only on the application-managed store.")
        embedder_id = str(embedder_id)
        if callable(operation_check):
            operation_check()
        preview = self.embedder_unregistration_preview(embedder_id)
        if preview["document_count"] and not confirm:
            raise PermissionError(
                "This embedder has linked files. Review the deletion summary and explicitly confirm unregistering it."
            )

        result: dict[str, Any] = {}
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock, self.vector_access_lock.write_lock():
            if callable(operation_check):
                operation_check()
            with self._jobs_lock:
                if self._active_ingestion_job_id or not self._ingestion_queue.empty():
                    raise RuntimeError(
                        "Cannot unregister an embedder while an ingestion job is active or queued."
                    )
            # Refresh the counts after acquiring the lifecycle locks so a newly
            # linked file cannot bypass the confirmation gate.
            preview = self.embedder_unregistration_preview(embedder_id)
            if preview["document_count"] and not confirm:
                raise PermissionError(
                    "This embedder has linked files. Explicit confirmation is required before deletion."
                )
            if preview["document_count"] and confirmation_token != preview["confirmation_token"]:
                raise ValueError(
                    "The linked files or profile database changed after the confirmation preview. "
                    "Refresh the deletion summary and confirm again."
                )

            profile_directory = self._embedder_database_directory(preview["database_name"])
            profile_vector_path = (profile_directory / "vectors.lancedb").resolve()
            was_active = bool(
                self.active_embedder_id == embedder_id
                or self.embedder_identity == embedder_id
                or self.vector_path.resolve() == profile_vector_path
            )
            tombstone: Path | None = None

            def commit_unregistration() -> None:
                nonlocal tombstone, result
                # Native model close and LanceDB handle close are deliberately
                # inside the irreversible commit boundary. They cannot be safely
                # interrupted once started.
                if self.embedder_identity == embedder_id:
                    self.unload_embedder()
                if was_active:
                    with self._vector_db_lock:
                        connection, self._vector_db_connection = self._vector_db_connection, None
                        self._chunks_table = None
                        close = getattr(connection, "close", None)
                        if callable(close):
                            close()

                profile_directory.parent.mkdir(parents=True, exist_ok=True)
                if profile_directory.exists():
                    tombstone = profile_directory.with_name(
                        f".{profile_directory.name}.deleting-{uuid.uuid4().hex}"
                    )
                    profile_directory.replace(tombstone)
                try:
                    result = self.store.unregister_embedder(embedder_id, confirm=confirm)
                except Exception:
                    if tombstone is not None and tombstone.exists() and not profile_directory.exists():
                        tombstone.replace(profile_directory)
                    if was_active:
                        self.vector_path = profile_vector_path
                        self._vector_db_loaded_at_startup = self._open_existing_vector_db()
                    raise

                if was_active:
                    self.active_embedder_id = None
                    self.active_library_id = None
                    self.pending_embedder_id = None if self.pending_embedder_id == embedder_id else self.pending_embedder_id
                    self.embedding_config = {}
                    self.embedder_dimension = None
                    self.embedder_path = None
                    self.store.set_setting("active_embedder_id", None)
                    self.store.set_setting("active_library_id", None)
                    self._switch_vector_database(LANCEDB_PATH)
                elif self.pending_embedder_id == embedder_id:
                    self.pending_embedder_id = None

                if tombstone is not None:
                    try:
                        shutil.rmtree(tombstone)
                        result["vector_database_deleted"] = True
                    except OSError as exc:
                        result["vector_database_deleted"] = False
                        result["vector_database_cleanup_pending"] = str(tombstone)
                        result["vector_database_cleanup_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    result["vector_database_deleted"] = not profile_directory.exists()
                result["model_file_deleted"] = False
                result["source_files_deleted"] = False

            if callable(operation_commit):
                if not operation_commit(commit_unregistration):
                    raise OperationCancelledError("Embedder unregister was cancelled before destructive cleanup.")
            else:
                commit_unregistration()
        return result

    def list_libraries(self) -> list[dict[str, Any]]:
        return self.store.list_libraries()

    def default_library_for_embedder(self, embedder_id: str) -> dict[str, Any] | None:
        """Find the preferred existing library for an embedder, if one exists."""
        if not self.store.get_embedder(embedder_id):
            raise KeyError("Embedder registration not found.")
        return self.store.default_library_for_embedder(embedder_id)

    def create_library(
        self, name: str, embedder_id: str | None = None, *,
        n_gpu_layers: int | None = None,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> dict[str, Any]:
        if self.registry_enabled:
            selected_embedder_id = embedder_id or self.pending_embedder_id or self.active_embedder_id
            if not selected_embedder_id:
                raise ValueError("Register or select an embedder before creating a library.")
            selected_embedder_id = str(selected_embedder_id)
            if not self.store.get_embedder(selected_embedder_id):
                raise KeyError("Embedder registration not found.")
            # Check switching constraints before inserting the library. Otherwise
            # a queued job could make activation fail after leaving an empty row.
            with self.library_switch_lock:
                model_change = (
                    self.embedder is None or self.embedder_identity != selected_embedder_id
                )
                if model_change:
                    with self._jobs_lock:
                        if self._active_ingestion_job_id or not self._ingestion_queue.empty():
                            raise RuntimeError(
                                "Cannot switch embedders while an ingestion job is active or queued."
                            )
                if callable(operation_check):
                    operation_check()
                library = self.store.create_library(name, selected_embedder_id)
                try:
                    # The newly created library is the natural active target.
                    if operation_check is not None or operation_commit is not None:
                        self.activate_library(
                            library["id"], n_gpu_layers,
                            operation_check=operation_check,
                            operation_commit=operation_commit,
                        )
                    else:
                        self.activate_library(library["id"])
                except Exception:
                    self.store.delete_library(library["id"])
                    raise
                return self.store.get_library(library["id"]) or library
        return self.store.create_library(name, embedder_id)

    def create_library_from_selection(
        self,
        *,
        name: str,
        target_embedder_id: str,
        source_library_id: str | None = None,
        topic_ids: list[str] | None = None,
        document_ids: list[str] | None = None,
        new_file_paths: list[str] | None = None,
        new_topic_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a library from selected source themes/files and re-embed them.

        Only source file paths and topic placement are copied. Source vector rows
        are never reused; every queued job indexes with the target embedder.
        """
        if not self.registry_enabled:
            raise RuntimeError("Selective multi-embedder library creation requires the embedder registry.")
        if not self.store.get_embedder(target_embedder_id):
            raise KeyError("Target embedder registration not found.")

        selected_topic_ids = {str(value) for value in (topic_ids or []) if str(value)}
        selected_document_ids = {str(value) for value in (document_ids or []) if str(value)}
        if (selected_topic_ids or selected_document_ids) and not source_library_id:
            raise ValueError("A source library is required when copying themes or files.")
        file_groups: dict[str | None, set[str]] = {}
        topic_rows: dict[str, dict[str, Any]] = {}
        topic_mapping: dict[str, str] = {}
        if source_library_id:
            if not self.store.get_library(source_library_id):
                raise KeyError("Source library not found.")
            with self.store._connection() as connection:
                rows = connection.execute(
                    "SELECT id,parent_topic_id,name,sort_order FROM topics WHERE library_id=?",
                    (source_library_id,),
                ).fetchall()
                topic_rows = {str(row["id"]): dict(row) for row in rows}
                unknown_topics = selected_topic_ids - set(topic_rows)
                if unknown_topics:
                    raise ValueError("One or more selected topics do not belong to the source library.")

                # Selecting a theme includes its descendants. Ancestors are
                # copied as empty containers when needed to preserve hierarchy.
                included_topic_ids: set[str] = set()
                for selected_id in selected_topic_ids:
                    included_topic_ids.update(self.store._topic_descendants(connection, selected_id))
                for topic_id in list(included_topic_ids):
                    parent_id = topic_rows[topic_id].get("parent_topic_id")
                    while parent_id and parent_id in topic_rows:
                        included_topic_ids.add(parent_id)
                        parent_id = topic_rows[parent_id].get("parent_topic_id")

                topic_documents = connection.execute(
                    "SELECT td.topic_id,td.document_id FROM topic_documents td "
                    "JOIN topics t ON t.id=td.topic_id WHERE t.library_id=?",
                    (source_library_id,),
                ).fetchall()
                root_documents = connection.execute(
                    "SELECT document_id FROM library_documents WHERE library_id=? AND is_root_reference=1",
                    (source_library_id,),
                ).fetchall()
                valid_source_documents = {
                    str(row["document_id"]) for row in topic_documents
                } | {str(row["document_id"]) for row in root_documents}
                unknown_documents = selected_document_ids - valid_source_documents
                if unknown_documents:
                    raise ValueError("One or more selected files do not belong to the source library.")

                # Individual file selections retain their source theme path.
                # Add only those themes and their ancestors, not their siblings.
                for row in topic_documents:
                    document_id = str(row["document_id"])
                    if document_id not in selected_document_ids:
                        continue
                    parent_id: str | None = str(row["topic_id"])
                    while parent_id and parent_id in topic_rows:
                        included_topic_ids.add(parent_id)
                        parent_id = topic_rows[parent_id].get("parent_topic_id")

                # Add files placed under selected themes or individually selected
                # files, preserving every selected placement.
                for row in topic_documents:
                    old_topic = str(row["topic_id"])
                    document_id = str(row["document_id"])
                    if old_topic in included_topic_ids and (
                        old_topic in selected_topic_ids
                        or document_id in selected_document_ids
                        or any(old_topic in self.store._topic_descendants(connection, selected_id)
                               for selected_id in selected_topic_ids)
                    ):
                        if (old_topic in selected_topic_ids or document_id in selected_document_ids
                                or any(old_topic in self.store._topic_descendants(connection, selected_id)
                                       for selected_id in selected_topic_ids)):
                            file_groups.setdefault(old_topic, set()).add(document_id)
                for row in root_documents:
                    document_id = str(row["document_id"])
                    if document_id in selected_document_ids:
                        file_groups.setdefault(None, set()).add(document_id)

                # Validate and resolve every selected source path before creating
                # the target library, so missing files cannot leave a partial copy.
                resolved_ids = set(selected_document_ids)
                for group in file_groups.values():
                    resolved_ids.update(group)
                source_documents = {
                    str(row["id"]): dict(row) for row in connection.execute(
                        "SELECT id,source_path,source_type FROM documents WHERE id IN ("
                        + (",".join("?" for _ in resolved_ids) if resolved_ids else "NULL") + ")",
                        tuple(resolved_ids),
                    ).fetchall()
                } if resolved_ids else {}
                missing_metadata = resolved_ids - set(source_documents)
                if missing_metadata:
                    raise ValueError("A selected source file has missing document metadata.")
                for document in source_documents.values():
                    source_path = Path(str(document["source_path"])).expanduser()
                    if not source_path.is_file():
                        raise FileNotFoundError(f"Selected source file is missing: {source_path}")
                    if source_path.suffix.casefold() not in {".pdf", ".txt"}:
                        raise ValueError(f"Unsupported selected source file: {source_path}")
        else:
            source_documents = {}

        for raw_path in new_file_paths or []:
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file() or path.suffix.casefold() not in {".pdf", ".txt"}:
                raise ValueError(f"New library files must be existing PDF/TXT files: {path}")
            file_groups.setdefault(None, set()).add(str(path))

        # Convert selected source-document IDs into source paths before handing
        # the work to the normal ingestion planner. New file paths are already
        # absolute paths and therefore remain unchanged.
        if source_documents:
            converted_groups: dict[str | None, set[str]] = {}
            for old_topic_id, values in file_groups.items():
                converted_groups[old_topic_id] = {
                    str(source_documents[value]["source_path"]) if value in source_documents else value
                    for value in values
                }
            file_groups = converted_groups

        # All validation is complete; create a separately assigned target.
        library = self.create_library(name, target_embedder_id)
        library_id = str(library["id"])
        created_topics: list[dict[str, Any]] = []
        job_ids: list[str] = []
        try:
            if source_library_id and topic_rows:
                included_topic_ids = set()
                with self.store._connection() as connection:
                    for selected_id in selected_topic_ids:
                        included_topic_ids.update(self.store._topic_descendants(connection, selected_id))
                    for topic_id in list(included_topic_ids):
                        parent_id = topic_rows[topic_id].get("parent_topic_id")
                        while parent_id and parent_id in topic_rows:
                            included_topic_ids.add(parent_id)
                            parent_id = topic_rows[parent_id].get("parent_topic_id")
                depth_cache: dict[str, int] = {}
                def topic_depth(topic_id: str) -> int:
                    if topic_id in depth_cache:
                        return depth_cache[topic_id]
                    parent_id = topic_rows[topic_id].get("parent_topic_id")
                    depth_cache[topic_id] = 0 if parent_id not in included_topic_ids else topic_depth(parent_id) + 1
                    return depth_cache[topic_id]

                for old_id in sorted(included_topic_ids, key=lambda value: (topic_depth(value), topic_rows[value]["sort_order"])):
                    old = topic_rows[old_id]
                    parent_old = old.get("parent_topic_id")
                    parent_new = topic_mapping.get(str(parent_old)) if parent_old else None
                    created = self.store.create_topic(library_id, str(old["name"]), parent_new)
                    topic_mapping[old_id] = str(created["id"])
                    created_topics.append(created)

            for topic_name in new_topic_names or []:
                cleaned = " ".join(str(topic_name).split()).strip()
                if cleaned:
                    created_topics.append(self.store.create_topic(library_id, cleaned, None))

            for old_topic_id, paths in file_groups.items():
                target_topic_id = topic_mapping.get(old_topic_id) if old_topic_id else None
                job_ids.append(self.start_ingestion(
                    sorted(paths), library_id, topic_id=target_topic_id, mode="parse_and_embed"
                ))
        except Exception:
            for job_id in job_ids:
                try:
                    self.cancel_ingestion(job_id)
                except Exception:
                    pass
            try:
                self.delete_library(library_id)
            except Exception:
                pass
            raise
        return {
            "library": self.store.get_library(library_id) or library,
            "copied_topic_count": len(created_topics),
            "selected_file_count": len({path for paths in file_groups.values() for path in paths}),
            "job_ids": job_ids,
            "target_embedder_id": target_embedder_id,
            "reembedding_required": bool(job_ids),
        }

    def _vector_settings(self) -> dict[str, str]:
        if self.registry_enabled and self.embedder_identity:
            return self.store.embedder_settings(self.embedder_identity)
        return self.store.settings()

    def _set_vector_setting(self, key: str, value: Any) -> None:
        if self.registry_enabled and self.embedder_identity:
            self.store.set_embedder_setting(self.embedder_identity, key, value)
        else:
            self.store.set_setting(key, value)

    def _vector_path_for_embedder(self, embedder: dict[str, Any]) -> Path:
        """Return the isolated LanceDB path for one immutable embedder identity."""
        return self.store.path.parent / "embedders" / str(embedder["database_name"]) / "vectors.lancedb"

    def _switch_vector_database(self, new_path: Path) -> None:
        """Close the previous LanceDB handle and attach the selected embedder DB."""
        resolved = Path(new_path).expanduser().resolve()
        if self.vector_path.resolve() == resolved:
            return
        with self._vector_db_lock:
            previous, self._vector_db_connection = self._vector_db_connection, None
            self._chunks_table = None
            close = getattr(previous, "close", None)
            if callable(close):
                close()
            self.vector_path = resolved
            self._vector_db_loaded_at_startup = self._open_existing_vector_db()

    def activate_library(
        self, library_id: str, n_gpu_layers: int | None = None, *,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
        operation_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Switch embedder/database with cancellation and visible lifecycle stages."""
        if callable(operation_progress):
            operation_progress({"stage": "waiting_for_lifecycle_locks"})
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock:
            if callable(operation_check):
                operation_check()
            if callable(operation_progress):
                operation_progress({"stage": "lifecycle_locks_acquired"})
            return self._activate_library_locked(
                library_id, n_gpu_layers,
                operation_check=operation_check, operation_commit=operation_commit,
                operation_progress=operation_progress,
            )

    def _resolve_registered_embedder_path(
        self, embedder: dict[str, Any], *,
        operation_check: Callable[[], None] | None = None,
        operation_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[Path, dict[str, Any], str]:
        """Resolve a registered GGUF by filename and repair its saved path."""
        stored_path = Path(str(embedder["model_path"])).expanduser().resolve()
        model_path: Path | None = None

        # The built-in BGE-M3 always prefers the canonical per-user model folder.
        # This repairs old project-specific paths even when the stale file still exists.
        if stored_path.name.casefold() == "bge-m3.f16.gguf":
            model_path = find_model_file(KNOWLEDGE_MODELS_DIR, stored_path.name)
        if model_path is None and stored_path.is_file():
            model_path = stored_path
        if model_path is None:
            model_path = find_model_file(KNOWLEDGE_MODELS_DIR, stored_path.name)
        if model_path is None:
            raise FileNotFoundError(
                f"Registered embedder file is missing: {stored_path.name}. "
                f"Also checked the default folder: {KNOWLEDGE_MODELS_DIR}. "
                "Place the file there or select it in Knowledge > Browse."
            )

        if callable(operation_progress):
            operation_progress({
                "stage": "resolving_registered_file", "model_path": str(model_path),
            })
        if model_path != stored_path:
            updated_embedder = self.store.update_embedder_model_path(
                str(embedder["id"]), str(model_path),
            )
            if updated_embedder is None:
                raise RuntimeError("The registered embedder disappeared while repairing its model path.")
            embedder = updated_embedder
        return model_path, embedder, ""


    def _activate_library_locked(
        self, library_id: str, n_gpu_layers: int | None = None, *,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
        operation_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Load the library's exact embedder and select its isolated vector DB."""
        if not self.registry_enabled:
            return {"library_id": library_id, "active": True, "registry_enabled": False}
        if callable(operation_check):
            operation_check()
        library = self.store.get_library(library_id)
        if library is None:
            raise KeyError("Library not found.")
        embedder_id = library.get("embedder_id")
        if not embedder_id:
            raise ValueError("This library has no assigned embedder. Select an embedder and create a new library.")
        embedder = self.store.get_embedder(str(embedder_id))
        if embedder is None:
            raise RuntimeError("The library references an embedder that is missing from the registry.")
        if callable(operation_progress):
            operation_progress({
                "stage": "registered_profile_found", "embedder_name": embedder.get("model_name"),
            })
        model_path, embedder, _legacy_identity_token = self._resolve_registered_embedder_path(
            embedder, operation_check=operation_check,
            operation_progress=operation_progress,
        )
        if callable(operation_check):
            operation_check()

        model_change = self.embedder is None or self.embedder_identity != embedder_id
        if n_gpu_layers is None:
            n_gpu_layers = (
                self.embedder_gpu_layers if self.embedder is not None
                else self.store._parse_setting(
                    self.store.settings().get("embedder_gpu_layers_requested"), -1
                )
            )
        # Do not unload or replace a model while queued work may still be using
        # it. Same-embedder library changes remain safe during an idle vector DB.
        if model_change:
            with self._jobs_lock:
                if self._active_ingestion_job_id or not self._ingestion_queue.empty():
                    raise RuntimeError(
                        "Cannot switch embedders while an ingestion job is active or queued."
                    )
            load_kwargs: dict[str, Any] = {
                "embedding_config": dict(embedder.get("config") or {}),
                "registered_embedder_id": str(embedder_id),
            }
            if operation_progress is not None:
                load_kwargs["operation_progress"] = operation_progress
            if operation_check is not None or operation_commit is not None:
                load_kwargs.update({
                    "operation_check": operation_check,
                    "operation_commit": operation_commit,
                })
            self.load_embedder(str(model_path), int(n_gpu_layers), **load_kwargs)

        if callable(operation_progress):
            operation_progress({"stage": "switching_vector_database"})

        def commit_profile_switch() -> None:
            with self.index_lock:
                self.embedding_config = dict(embedder.get("config") or {})
                self.embedder_path = str(model_path)
                if embedder.get("embedding_dimension"):
                    self.embedder_dimension = int(embedder["embedding_dimension"])
                else:
                    self.embedder_dimension = None
                self._switch_vector_database(self._vector_path_for_embedder(embedder))
                self.active_embedder_id = str(embedder_id)
                self.active_library_id = str(library_id)
                self.pending_embedder_id = str(embedder_id)
                self.store.set_setting("active_embedder_id", embedder_id)
                self.store.set_setting("active_library_id", library_id)

        if callable(operation_commit):
            if not operation_commit(commit_profile_switch):
                raise OperationCancelledError("Embedder profile switch was cancelled before commit.")
        else:
            commit_profile_switch()
        if callable(operation_progress):
            operation_progress({"stage": "profile_activated", "library_id": library_id})
        return {
            "active": True,
            "library_id": library_id,
            "library_name": library["name"],
            "embedder_id": embedder_id,
            "embedder_name": embedder["model_name"],
            "model_path": str(model_path),
            "model_filename": model_path.name,
            "database_path": str(self.vector_path),
            "embedding_dimension": self.embedder_dimension,
            "gpu_layers": self.embedder_gpu_layers,
        }

    def ensure_library_active(self, library_id: str) -> None:
        """Ensure indexing/retrieval runs against the library's assigned model DB."""
        if not self.registry_enabled:
            return
        library = self.store.get_library(library_id)
        if library is None:
            raise KeyError("Library not found.")
        embedder_id = library.get("embedder_id")
        if not embedder_id:
            raise ValueError("The selected library does not have an assigned embedder.")
        embedder = self.store.get_embedder(str(embedder_id))
        if embedder is None:
            raise RuntimeError("The selected library's embedder is not registered.")
        target_path = self._vector_path_for_embedder(embedder)
        if (self.active_embedder_id != embedder_id or self.embedder is None
                or self.embedder_identity != embedder_id or self.vector_path.resolve() != target_path.resolve()):
            self.activate_library(library_id)
        elif self.active_library_id != library_id:
            self.active_library_id = library_id
            self.store.set_setting("active_library_id", library_id)

    def bind_session_store(self, session_store: Any) -> None:
        """Bind the persistent chat library for standalone/topic context routing."""
        resolver = getattr(session_store, "get_chat_folder_id", None)
        members_resolver = getattr(session_store, "get_chat_ids_for_folder", None)
        self.store.set_chat_folder_resolver(
            resolver if callable(resolver) else None,
            members_resolver if callable(members_resolver) else None,
        )

    def get_chat_settings(self, chat_id: str) -> dict[str, Any]:
        """Read saved Knowledge settings without requiring model availability.

        The Knowledge manager must remain accessible when a registered GGUF has
        been moved or removed so the user can repair its path. Runtime activation
        belongs to explicit library activation, ingestion and retrieval paths.
        """
        settings = self.store.get_chat_settings(chat_id)
        _resolved_config, documents = self.store.resolve_chat_documents(chat_id)
        settings["enabled_document_count"] = len({str(item.get("id")) for item in documents if item.get("id")})
        return settings

    def save_chat_settings(self, chat_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist Knowledge settings independently from embedder availability.

        Saving UI configuration must not implicitly load or switch a native
        model. The selected library is activated explicitly before operations
        that actually need its vectors or embedder.
        """
        settings = self.store.save_chat_settings(chat_id, payload)
        _resolved_config, documents = self.store.resolve_chat_documents(chat_id)
        settings["enabled_document_count"] = len({str(item.get("id")) for item in documents if item.get("id")})
        return settings

    def resolve_chat_documents(self, chat_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        settings = self.get_chat_settings(chat_id)
        return self.store.resolve_chat_documents(chat_id)

