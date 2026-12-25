"""LanceDB connection, ANN indexing, maintenance, and vector cleanup."""

from __future__ import annotations

import logging
import re
from typing import Any

from .knowledge_common import (
    ANN_INDEX_MAX_PARTITIONS, ANN_INDEX_MIN_ROWS, VECTOR_SEARCH_METRIC,
    _normalise_vector, _now,
)

LOGGER = logging.getLogger(__name__)
PENDING_INDEX_CLEANUP_SETTING = "pending_index_version_cleanup"

class KnowledgeVectorMixin:
    """Mixin for vector operations."""

    def _open_existing_vector_db(self) -> bool:
        """Open an existing LanceDB chunks table during application startup.

        The SQLite metadata store is initialized by KnowledgeStore. This opens
        and caches the vector database too when its directory/table already
        exists, but does not create an empty database or load an embedding model.
        """
        if not self.vector_path.is_dir():
            return False
        try:
            import lancedb
            db = lancedb.connect(str(self.vector_path))
            names = db.table_names() if hasattr(db, "table_names") else db.list_tables()
            self._vector_db_connection = db
            if "chunks" not in names:
                return False
            self._chunks_table = db.open_table("chunks")
            return True
        except Exception as exc:
            # Keep the application available if the optional vector store is
            # absent or cannot be opened; report the problem when RAG is used.
            import logging
            logging.getLogger(__name__).warning(
                "Existing LanceDB database could not be opened at startup: %s", exc
            )
            self._vector_db_connection = None
            self._chunks_table = None
            return False


    @staticmethod
    def _vector_row_count(table: Any) -> int:
        count_rows = getattr(table, "count_rows", None)
        if callable(count_rows):
            return int(count_rows())
        to_arrow = getattr(table, "to_arrow", None)
        if callable(to_arrow):
            return int(to_arrow().num_rows)
        return 0


    @staticmethod
    def _has_vector_ann_index(table: Any) -> bool | None:
        """Return True/False when inspectable, or None when index state is unknown."""
        list_indices = getattr(table, "list_indices", None)
        if not callable(list_indices):
            return None
        try:
            indices = list_indices()
        except Exception as exc:
            LOGGER.debug("LanceDB ANN index inspection is unavailable: %s", exc, exc_info=True)
            return None
        for item in indices or []:
            if isinstance(item, dict):
                columns = item.get("columns") or item.get("column") or []
            else:
                columns = getattr(item, "columns", None) or getattr(item, "column", None) or []
            if isinstance(columns, str):
                columns = [columns]
            if "vector" in columns:
                return True
        return False


    def ensure_ann_index(self, *, rebuild: bool = False) -> dict[str, Any]:
        """Create/update a cosine IVF-PQ index once the collection is large enough."""
        with self.index_lock, self.vector_access_lock.write_lock():
            _db, table = self._vector_db_for_cleanup()
            if table is None:
                raise RuntimeError("The LanceDB chunks table is not available for ANN indexing.")
            row_count = self._vector_row_count(table)
            if row_count < ANN_INDEX_MIN_ROWS:
                return {
                    "status": "skipped_small_collection", "row_count": row_count,
                    "minimum_rows": ANN_INDEX_MIN_ROWS, "index_type": None,
                }
            settings = self._vector_settings()
            previously_indexed_rows = self.store._parse_setting(
                settings.get("ann_indexed_row_count"), 0
            )
            try:
                previously_indexed_rows = int(previously_indexed_rows or 0)
            except (TypeError, ValueError):
                previously_indexed_rows = 0
            has_index = self._has_vector_ann_index(table)
            if has_index is None:
                # Do not mistake an inspection failure for proof that no index
                # exists. Creating a second index could fail or disturb a valid one.
                LOGGER.info(
                    "ANN index state could not be inspected; leaving the existing index unchanged."
                )
                return {
                    "status": "index_state_unknown",
                    "row_count": row_count,
                    "index_type": None,
                    "note": "Index inspection unavailable; index creation was skipped safely.",
                }
            growth_requires_rebuild = (
                has_index and previously_indexed_rows > 0
                and row_count >= max(ANN_INDEX_MIN_ROWS, int(previously_indexed_rows * 1.25))
            )
            if has_index and not rebuild and not growth_requires_rebuild:
                return {
                    "status": "already_indexed", "row_count": row_count,
                    "indexed_row_count": previously_indexed_rows, "index_type": "IVF_PQ",
                }

            dimension = (
                self.embedder_dimension
                if getattr(self, "registry_enabled", False) and self.embedder_dimension
                else self.store._parse_setting(settings.get("embedding_dimension"), 1024)
            )
            try:
                dimension = int(dimension)
            except (TypeError, ValueError):
                dimension = 1024
            num_partitions = max(1, min(ANN_INDEX_MAX_PARTITIONS, row_count // 1000))
            num_sub_vectors = min(64, max(1, dimension // 8))
            while num_sub_vectors > 1 and dimension % num_sub_vectors:
                num_sub_vectors -= 1

            kwargs = {
                "vector_column_name": "vector",
                "metric": VECTOR_SEARCH_METRIC,
                "index_type": "IVF_PQ",
                "num_partitions": num_partitions,
                "num_sub_vectors": num_sub_vectors,
                "replace": bool(rebuild or has_index),
            }
            create_index = getattr(table, "create_index", None)
            if not callable(create_index):
                raise RuntimeError("This LanceDB version does not expose table.create_index().")
            try:
                create_index(**kwargs)
            except TypeError:
                # Keep compatibility with LanceDB releases where replace or
                # index_type is absent from the Python method signature.
                kwargs.pop("replace", None)
                try:
                    create_index(**kwargs)
                except TypeError:
                    kwargs.pop("index_type", None)
                    kwargs.pop("num_sub_vectors", None)
                    create_index(**kwargs)

            self._set_vector_setting("ann_indexed_row_count", row_count)
            self._set_vector_setting("ann_index_updated_at", _now())
            self._set_vector_setting("ann_index_type", "IVF_PQ")
            return {
                "status": "created" if not has_index else "rebuilt",
                "row_count": row_count,
                "num_partitions": num_partitions,
                "num_sub_vectors": num_sub_vectors,
                "metric": VECTOR_SEARCH_METRIC,
                "index_type": "IVF_PQ",
            }


    def _pending_index_version_cleanups(self) -> list[dict[str, Any]]:
        settings = self._vector_settings()
        values = self.store._parse_setting(
            settings.get(PENDING_INDEX_CLEANUP_SETTING), []
        )
        return [item for item in values if isinstance(item, dict)] if isinstance(values, list) else []

    def _save_pending_index_version_cleanups(
        self, entries: list[dict[str, Any]],
    ) -> None:
        if len(entries) > 1000:
            raise RuntimeError(
                "The pending vector-cleanup queue is full; refusing to discard older cleanup records."
            )
        self._set_vector_setting(PENDING_INDEX_CLEANUP_SETTING, entries)

    def _record_pending_index_version_cleanup(
        self, document_id: str, index_version: str, error: Exception,
    ) -> bool:
        """Persist an obsolete/incomplete index version for a later safe retry."""
        if not re.fullmatch(r"[0-9a-fA-F]{32}", str(document_id)) or not re.fullmatch(
            r"[0-9a-fA-F]{32}", str(index_version)
        ):
            LOGGER.error("Refusing to queue invalid vector cleanup identifiers.")
            return False
        try:
            entries = self._pending_index_version_cleanups()
            existing = next((
                item for item in entries
                if item.get("document_id") == document_id
                and item.get("index_version") == index_version
            ), None)
            if existing is None:
                entries.append({
                    "document_id": document_id,
                    "index_version": index_version,
                    "attempts": 0,
                })
            self._save_pending_index_version_cleanups(entries)
        except Exception:
            LOGGER.exception(
                "Could not persist pending vector cleanup for document %s, index version %s.",
                document_id, index_version,
            )
            return False
        LOGGER.info(
            "Vector cleanup queued for document %s, index version %s: %s",
            document_id, index_version, error,
        )
        return True

    def _retry_pending_index_version_cleanups(
        self, table: Any, *, lock_already_held: bool = False,
    ) -> dict[str, int]:
        """Retry exact index-version deletions without touching active versions."""
        entries = self._pending_index_version_cleanups()
        if not entries or table is None:
            return {"cleaned": 0, "pending": len(entries)}

        def retry() -> tuple[int, list[dict[str, Any]]]:
            cleaned = 0
            pending: list[dict[str, Any]] = []
            for item in entries:
                document_id = str(item.get("document_id") or "")
                index_version = str(item.get("index_version") or "")
                if not re.fullmatch(r"[0-9a-fA-F]{32}", document_id) or not re.fullmatch(
                    r"[0-9a-fA-F]{32}", index_version
                ):
                    # Preserve malformed records for inspection rather than
                    # silently dropping evidence of potentially stale rows.
                    LOGGER.error("Malformed pending vector-cleanup entry retained for inspection.")
                    pending.append(dict(item))
                    continue
                try:
                    table.delete(
                        f"document_id = '{document_id}' AND index_version = '{index_version}'"
                    )
                    cleaned += 1
                except Exception as exc:
                    failed = dict(item)
                    failed["attempts"] = int(failed.get("attempts") or 0) + 1
                    failed["last_error"] = f"{type(exc).__name__}: {exc}"
                    pending.append(failed)
                    LOGGER.debug(
                        "Vector cleanup retry remains pending for document %s, index version %s: %s",
                        document_id, index_version, exc,
                    )
            return cleaned, pending

        if lock_already_held:
            cleaned, pending = retry()
        else:
            with self.vector_access_lock.write_lock():
                cleaned, pending = retry()
        self._save_pending_index_version_cleanups(pending)
        return {"cleaned": cleaned, "pending": len(pending)}

    def maintain_vectors(
        self, *, rebuild_index: bool = False, cleanup_older_than_days: int = 7,
    ) -> dict[str, Any]:
        """Compact LanceDB fragments and prune old versions, then ensure ANN search."""
        import logging
        from datetime import timedelta

        with self.index_lock, self.vector_access_lock.write_lock():
            _db, table = self._vector_db_for_cleanup()
            if table is None:
                raise RuntimeError("The LanceDB chunks table is not available for maintenance.")
            maintenance: dict[str, Any] = {
                "compaction": "not_supported", "old_versions": "not_cleaned"
            }
            cleanup_retry = self._retry_pending_index_version_cleanups(
                table, lock_already_held=True
            )
            maintenance["pending_index_cleanup"] = cleanup_retry
            optimize = getattr(table, "optimize", None)
            if callable(optimize):
                try:
                    maintenance["compaction"] = str(optimize())
                except Exception as exc:
                    maintenance["compaction"] = "failed"
                    maintenance["compaction_error"] = f"{type(exc).__name__}: {exc}"
            cleanup = getattr(_db, "cleanup_old_versions", None)
            if callable(cleanup):
                try:
                    try:
                        cleaned = cleanup(
                            older_than=timedelta(days=max(1, min(3650, cleanup_older_than_days)))
                        )
                    except TypeError:
                        cleaned = cleanup()
                    maintenance["old_versions"] = str(cleaned)
                except Exception as exc:
                    maintenance["old_versions"] = "failed"
                    maintenance["old_versions_error"] = f"{type(exc).__name__}: {exc}"
            try:
                maintenance["ann_index"] = self.ensure_ann_index(rebuild=rebuild_index)
            except Exception as exc:
                logging.getLogger(__name__).exception("LanceDB ANN index maintenance failed")
                maintenance["ann_index"] = {
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}"
                }
            maintenance["row_count"] = self._vector_row_count(table)
            return maintenance


    def reset_active_embedder_vector_table(self, embedding_model: str) -> dict[str, Any]:
        """Drop only the active embedder's chunks table before a full rebuild.

        Callers must invalidate SQLite index-profile activation first. The table
        is recreated lazily with the current Arrow schema by ``_vector_db``.
        """
        identity = str(embedding_model or "").strip()
        active_identity = str(
            getattr(self, "embedder_identity", None)
            or (self._model_identity(self.embedder_path) if self.embedder_path else "")
        )
        if not identity or identity != active_identity:
            raise RuntimeError(
                "Refresh can only replace the vector table belonging to the currently loaded embedder."
            )

        dropped = False
        with self.vector_access_lock.write_lock(), self._vector_db_lock:
            db = self._vector_db_connection
            if db is None and self.vector_path.is_dir():
                import lancedb
                db = lancedb.connect(str(self.vector_path))
                self._vector_db_connection = db
            if db is not None:
                names = db.table_names() if hasattr(db, "table_names") else db.list_tables()
                if "chunks" in names:
                    db.drop_table("chunks")
                    dropped = True
            self._chunks_table = None
            self._vector_db_loaded_at_startup = False

        # The table is a complete rebuild target. Old retry records and ANN
        # counts refer to rows that no longer exist and must not survive it.
        self._save_pending_index_version_cleanups([])
        self._set_vector_setting("ann_indexed_row_count", 0)
        self._set_vector_setting("ann_index_updated_at", "")
        self._set_vector_setting("ann_index_type", "")
        return {"table_dropped": dropped, "vector_path": str(self.vector_path)}


    def _vector_db(self) -> tuple[Any, Any]:
        """Return the chunks table, coordinating first-time table creation."""
        try:
            import lancedb
            import pyarrow as pa
        except Exception as exc:
            raise RuntimeError("Install lancedb and pyarrow to use document vector search.") from exc

        # Keep a consistent lock order: vector access first, then the connection
        # lock. Deletion/maintenance use the same order and cannot deadlock with
        # first-time table creation.
        with self.vector_access_lock.write_lock(), self._vector_db_lock:
            db = self._vector_db_connection
            if db is None:
                self.vector_path.mkdir(parents=True, exist_ok=True)
                db = lancedb.connect(str(self.vector_path))
                self._vector_db_connection = db

            names = db.table_names() if hasattr(db, "table_names") else db.list_tables()
            if "chunks" not in names:
                with self.embedder_lock:
                    if self.embedder is None:
                        raise RuntimeError("Activate a library with a registered embedder before indexing documents.")
                    if self.embedder_dimension is None:
                        self.embedder_dimension = len(_normalise_vector(self.embedder.embed("dimension probe")))
                    dimension = self.embedder_dimension
                schema = pa.schema([
                    pa.field("chunk_id", pa.string()),
                    pa.field("document_id", pa.string()),
                    pa.field("index_version", pa.string()),
                    pa.field("chunk_index", pa.int32()),
                    pa.field("text", pa.string()),
                    pa.field("page_start", pa.int32()),
                    pa.field("page_end", pa.int32()),
                    pa.field("char_start", pa.int64()),
                    pa.field("char_end", pa.int64()),
                    pa.field("token_count", pa.int32()),
                    pa.field("content_hash", pa.string()),
                    pa.field("embedding_model", pa.string()),
                    pa.field("chunker_version", pa.string()),
                    pa.field("vector", pa.list_(pa.float32(), dimension)),
                ])
                db.create_table("chunks", schema=schema)
                if getattr(self, "registry_enabled", False) and self.embedder_identity:
                    self.store.set_embedder_dimension(self.embedder_identity, dimension)
                else:
                    self.store.set_setting("embedding_dimension", dimension)

            table = self._chunks_table
            if table is None:
                table = db.open_table("chunks")
                self._chunks_table = table

            expected_dim = (
                self.embedder_dimension if getattr(self, "registry_enabled", False)
                else self.store._parse_setting(self.store.settings().get("embedding_dimension"))
            )
            if expected_dim is not None:
                try:
                    expected_dim = int(expected_dim)
                except (TypeError, ValueError):
                    expected_dim = None
            if expected_dim is not None:
                with self.embedder_lock:
                    if self.embedder is None:
                        raise RuntimeError("Activate a library with a registered embedder before using vector storage.")
                    if self.embedder_dimension is None:
                        self.embedder_dimension = len(_normalise_vector(self.embedder.embed("dimension probe")))
                        if getattr(self, "registry_enabled", False) and self.embedder_identity:
                            self.store.set_embedder_dimension(self.embedder_identity, self.embedder_dimension)
                    actual_dim = self.embedder_dimension
                if actual_dim != expected_dim:
                    raise RuntimeError(
                        f"Embedding dimension mismatch: stored index uses {expected_dim}, "
                        f"the active embedder produces {actual_dim}. Keep the library embedder fixed "
                        "or create a separate vector database for another embedding model."
                    )
            return db, table


    def _registered_vector_paths(self) -> list[Any]:
        """Return every vector database path known to the embedder registry."""
        if not getattr(self, "registry_enabled", False):
            return [self.vector_path]
        paths = [
            self._vector_path_for_embedder(item)
            for item in self.store.list_embedders()
        ]
        # Include the active path in case a registry row was removed after a
        # partial maintenance operation.
        paths.append(self.vector_path)
        return list(dict.fromkeys(path.expanduser().resolve() for path in paths))


    def _all_vector_document_ids(self) -> set[str]:
        """Collect document IDs across every registered embedder database."""
        if not getattr(self, "registry_enabled", False):
            _db, table = self._vector_db_for_cleanup()
            if table is None:
                return set()
            document_ids = self._vector_document_ids(table)
            if document_ids is None:
                raise RuntimeError("Could not inspect document IDs in the active vector database.")
            return document_ids

        import lancedb

        document_ids: set[str] = set()
        active_path = self.vector_path.expanduser().resolve()
        for path in self._registered_vector_paths():
            if not path.is_dir():
                continue
            db = None
            owned_connection = False
            try:
                if path == active_path:
                    db, table = self._vector_db_for_cleanup()
                else:
                    db = lancedb.connect(str(path))
                    owned_connection = True
                    names = db.table_names() if hasattr(db, "table_names") else db.list_tables()
                    table = db.open_table("chunks") if "chunks" in names else None
                if table is None:
                    continue
                ids = self._vector_document_ids(table)
                if ids is None:
                    raise RuntimeError(f"Could not inspect document IDs in vector database: {path}")
                document_ids.update(ids)
            finally:
                if owned_connection:
                    close = getattr(db, "close", None)
                    if callable(close):
                        close()
        return document_ids


    def _delete_vector_rows_for_documents(self, document_ids: list[str]) -> dict[str, Any]:
        """Delete vector rows for metadata records that have become unreachable."""
        cleaned_ids = [
            value for value in dict.fromkeys(str(item) for item in document_ids)
            if re.fullmatch(r"[0-9a-fA-F]{32}", value)
        ]
        if not cleaned_ids:
            return {"vectors_deleted": 0}
        deleted = 0
        failures: list[str] = []
        with self.vector_access_lock.write_lock():
            if not getattr(self, "registry_enabled", False):
                _db, table = self._vector_db_for_cleanup()
                if table is None:
                    return {"vectors_deleted": 0, "vector_cleanup_skipped": True}
                for offset in range(0, len(cleaned_ids), 100):
                    batch = cleaned_ids[offset:offset + 100]
                    expression = "document_id IN (" + ",".join(f"'{item}'" for item in batch) + ")"
                    table.delete(expression)
                    deleted += len(batch)
                return {"vectors_deleted": deleted}

            import lancedb
            active_path = self.vector_path.expanduser().resolve()
            for path in self._registered_vector_paths():
                if not path.is_dir():
                    continue
                db = None
                owned_connection = False
                try:
                    if path == active_path:
                        db, table = self._vector_db_for_cleanup()
                    else:
                        db = lancedb.connect(str(path))
                        owned_connection = True
                        names = db.table_names() if hasattr(db, "table_names") else db.list_tables()
                        table = db.open_table("chunks") if "chunks" in names else None
                    if table is None:
                        continue
                    for offset in range(0, len(cleaned_ids), 100):
                        batch = cleaned_ids[offset:offset + 100]
                        expression = "document_id IN (" + ",".join(f"'{item}'" for item in batch) + ")"
                        table.delete(expression)
                        deleted += len(batch)
                except Exception as exc:
                    failures.append(f"{path}: {type(exc).__name__}: {exc}")
                finally:
                    if owned_connection:
                        close = getattr(db, "close", None)
                        if callable(close):
                            close()
        result = {"vectors_deleted": deleted}
        if failures:
            result["vector_cleanup_errors"] = failures
            result["vector_cleanup_error"] = "; ".join(failures)
        return result


    def delete_library(self, library_id: str) -> dict[str, Any]:
        """Delete a library and purge vectors for documents it orphaned."""
        if getattr(self, "registry_enabled", False):
            self.ensure_library_active(library_id)
        # The index lock prevents activation from swapping the active database
        # during cleanup. Do not take library_switch_lock here: a retrieval may
        # be reranking outside the vector read lock and must be allowed to finish
        # its final source validation after this deletion commits.
        with self.index_lock, self.vector_access_lock.write_lock():
            result = self.store.delete_library(library_id)
            if getattr(self, "active_library_id", None) == library_id:
                self.active_library_id = None
                self.store.set_setting("active_library_id", None)
            try:
                result.update(self._delete_vector_rows_for_documents(
                    result.get("orphaned_document_ids", [])
                ))
            except Exception as exc:
                result["vectors_deleted"] = 0
                result["vector_cleanup_error"] = f"{type(exc).__name__}: {exc}"
            return result


    def clear_library(self, library_id: str) -> dict[str, Any]:
        """Clear a library while preserving its identity for future imports."""
        if getattr(self, "registry_enabled", False):
            self.ensure_library_active(library_id)
        with self.index_lock, self.vector_access_lock.write_lock():
            result = self.store.clear_library(library_id)
            try:
                result.update(self._delete_vector_rows_for_documents(
                    result.get("orphaned_document_ids", [])
                ))
            except Exception as exc:
                result["vectors_deleted"] = 0
                result["vector_cleanup_error"] = f"{type(exc).__name__}: {exc}"
            return result


    def delete_topic(self, topic_id: str) -> dict[str, Any]:
        """Delete one topic subtree and purge vectors for newly orphaned files."""
        if getattr(self, "registry_enabled", False):
            with self.store._connection() as connection:
                row = connection.execute("SELECT library_id FROM topics WHERE id=?", (topic_id,)).fetchone()
            if row:
                self.ensure_library_active(str(row["library_id"]))
        return self.delete_topics([topic_id])

    def delete_topics(
        self, topic_ids: list[str], library_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete multiple topic subtrees atomically and purge orphan vectors."""
        if getattr(self, "registry_enabled", False) and library_id:
            self.ensure_library_active(library_id)
        with self.index_lock, self.vector_access_lock.write_lock():
            result = self.store.delete_topics(topic_ids, library_id=library_id)
            try:
                result.update(self._delete_vector_rows_for_documents(
                    result.get("orphaned_document_ids", [])
                ))
            except Exception as exc:
                result["vectors_deleted"] = 0
                result["vector_cleanup_error"] = f"{type(exc).__name__}: {exc}"
            return result


    @staticmethod
    def _vector_document_ids(table: Any) -> set[str] | None:
        """Read distinct document IDs from LanceDB without loading vector values."""
        to_arrow = getattr(table, "to_arrow", None)
        if not callable(to_arrow):
            return None
        try:
            arrow_table = to_arrow(columns=["document_id"])
        except TypeError:
            try:
                arrow_table = to_arrow()
            except Exception as exc:
                raise RuntimeError(
                    f"Could not inspect document IDs in the vector table: {type(exc).__name__}: {exc}"
                ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Could not inspect document IDs in the vector table: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            values = arrow_table.column("document_id").to_pylist()
        except AttributeError:
            try:
                values = arrow_table["document_id"].to_pylist()
            except Exception:
                return None
        except Exception:
            return None
        return {str(value) for value in values if value}


    def garbage_collect(
        self, valid_chat_ids: list[str] | set[str] | tuple[str, ...] | None = None,
        *, dry_run: bool = True,
    ) -> dict[str, Any]:
        """Collect orphaned metadata and vectors, without touching source files."""
        vector_guard = self.vector_access_lock.read_lock() if dry_run else self.vector_access_lock.write_lock()
        with self.index_lock, vector_guard:
            result = self.store.garbage_collect_orphans(valid_chat_ids, dry_run=dry_run)
            result["vectors_deleted"] = 0
            result["orphaned_vector_documents"] = 0
            result["orphaned_vector_document_ids"] = []
            try:
                # In multi-embedder mode, stale vector rows can exist in any
                # registered database, not just the currently selected library.
                vector_document_ids = self._all_vector_document_ids()
                # Metadata orphans will disappear from SQLite during a
                # confirmed run; include them in the vector sweep now.
                retained_document_ids = self.store.all_document_ids() - set(
                    result.get("orphaned_document_ids", [])
                )
                orphan_vector_ids = sorted(vector_document_ids - retained_document_ids)
                result["orphaned_vector_documents"] = len(orphan_vector_ids)
                result["orphaned_vector_document_ids"] = orphan_vector_ids
                if not dry_run:
                    vector_result = self._delete_vector_rows_for_documents(orphan_vector_ids)
                    result.update(vector_result)
            except Exception as exc:
                result["vector_cleanup_error"] = f"{type(exc).__name__}: {exc}"
            return result


    def remove_document_reference(
        self, document_id: str, library_id: str, source_topic_id: str | None = None,
        remove_root_reference: bool = False,
    ) -> dict[str, Any]:
        """Remove a document placement and clean global vectors only if unreferenced."""
        with self.library_switch_lock, self.index_lock:
            result = self.store.remove_document_reference(
                document_id, library_id, source_topic_id, remove_root_reference
            )
            if result.get("document_deleted"):
                try:
                    if getattr(self, "registry_enabled", False):
                        # A global document can have profiles in several vector
                        # databases. Remove the orphan from every embedder DB.
                        result.update(self._delete_vector_rows_for_documents([document_id]))
                    else:
                        with self.vector_access_lock.write_lock():
                            _db, table = self._vector_db_for_cleanup()
                            if table is not None:
                                table.delete(f"document_id = '{document_id}'")
                        result["vectors_deleted"] = True
                except Exception as exc:
                    # Metadata is already unreachable from libraries, so stale
                    # vectors cannot be retrieved. Report cleanup failure clearly.
                    result["vectors_deleted"] = False
                    result["vector_cleanup_error"] = f"{type(exc).__name__}: {exc}"
            else:
                result["vectors_deleted"] = False
            return result


    def _vector_db_for_cleanup(self) -> tuple[Any, Any]:
        if not self.vector_path.exists():
            return None, None
        with self._vector_db_lock:
            if self._vector_db_connection is not None:
                return self._vector_db_connection, self._chunks_table
            try:
                import lancedb
            except Exception as exc:
                raise RuntimeError("LanceDB is not installed; vector cleanup could not run.") from exc
            db = lancedb.connect(str(self.vector_path))
            names = db.table_names() if hasattr(db, "table_names") else db.list_tables()
            table = db.open_table("chunks") if "chunks" in names else None
            self._vector_db_connection = db
            self._chunks_table = table
            return db, table

