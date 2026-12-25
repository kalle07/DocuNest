"""Documents operations for KnowledgeStore."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from ..knowledge_common import CHUNKER_VERSION
from ..knowledge_common import PARSER_VERSION
from ..knowledge_common import KnowledgeDuplicateFilenameError
from ..knowledge_common import _now
from ..knowledge_common import _sha256_file
from ..knowledge_common import _stable_document_id


class DocumentOperations:
    """Provide document and imported-source identity operations for KnowledgeStore."""

    def list_imported_sources(self) -> list[dict[str, Any]]:
        """Return the persisted PDF/TXT source hash index."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM imported_sources ORDER BY path COLLATE NOCASE"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_imported_sources_by_sha(self, sha256: str) -> list[dict[str, Any]]:
        """Find every known imported PDF/TXT with the exact source SHA-256."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM imported_sources WHERE sha256=? ORDER BY path COLLATE NOCASE",
                (str(sha256).lower(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_referenced_import_source_paths(self) -> set[str]:
        """Return source and parsed-text paths still referenced by a library.

        Legacy import indexing must not resurrect source identities belonging
        only to documents that have already been removed from every library.
        """
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT d.source_path AS path FROM documents d "
                "JOIN library_documents ld ON ld.document_id=d.id "
                "UNION SELECT DISTINCT d.text_path AS path FROM documents d "
                "JOIN library_documents ld ON ld.document_id=d.id "
                "WHERE d.text_path IS NOT NULL AND d.text_path<>''"
            ).fetchall()
        return {str(Path(row["path"]).expanduser().resolve()) for row in rows if row["path"]}

    def upsert_imported_source(
        self, path: str, sha256: str, source_type: str, file_size: int,
        modified_ns: int, original_path: str | None = None,
    ) -> None:
        """Persist current source identity independently of its embedding profile."""
        source = Path(path).expanduser().resolve()
        kind = str(source_type).lower()
        if kind not in {"pdf", "txt"}:
            raise ValueError("Imported source type must be PDF or TXT.")
        now = _now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO imported_sources(path,original_path,sha256,source_type,file_size,modified_ns,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
                "original_path=excluded.original_path,sha256=excluded.sha256,source_type=excluded.source_type,"
                "file_size=excluded.file_size,modified_ns=excluded.modified_ns,updated_at=excluded.updated_at",
                (str(source), str(original_path) if original_path else None, str(sha256).lower(), kind,
                 int(file_size), int(modified_ns), now, now),
            )

    def remove_imported_source(self, path: str) -> None:
        """Remove one path from the duplicate index without touching its file."""
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM imported_sources WHERE path=?", (str(Path(path).expanduser().resolve()),)
            )

    def _add_document_reference_with_connection(
        self, connection: Any, library_id: str, document_id: str,
        topic_id: str | None = None,
    ) -> None:
        """Add a library/topic placement using a caller-owned transaction."""
        if not connection.execute("SELECT 1 FROM libraries WHERE id=?", (library_id,)).fetchone():
            raise KeyError("Library not found.")
        if not connection.execute("SELECT 1 FROM documents WHERE id=?", (document_id,)).fetchone():
            raise KeyError("Document not found.")
        if topic_id and not connection.execute(
            "SELECT 1 FROM topics WHERE id=? AND library_id=?", (topic_id, library_id)
        ).fetchone():
            raise KeyError("Topic not found in this library.")
        target_name = connection.execute(
            "SELECT source_path FROM documents WHERE id=?", (document_id,)
        ).fetchone()["source_path"]
        if topic_id:
            existing_rows = connection.execute(
                "SELECT d.id,d.source_path FROM topic_documents td "
                "JOIN documents d ON d.id=td.document_id WHERE td.topic_id=?", (topic_id,)
            ).fetchall()
            topic_name = connection.execute(
                "SELECT name FROM topics WHERE id=?", (topic_id,)
            ).fetchone()["name"]
        else:
            existing_rows = connection.execute(
                "SELECT d.id,d.source_path FROM library_documents ld "
                "JOIN documents d ON d.id=ld.document_id "
                "WHERE ld.library_id=? AND ld.is_root_reference=1", (library_id,)
            ).fetchall()
            topic_name = "Library root"
        incoming_name = Path(str(target_name)).name.casefold()
        duplicate = next((
            row for row in existing_rows
            if str(row["id"]) != document_id
            and Path(str(row["source_path"])).name.casefold() == incoming_name
        ), None)
        if duplicate:
            stem, suffix = Path(str(target_name)).stem, Path(str(target_name)).suffix
            used_names = {
                Path(str(row["source_path"])).name.casefold() for row in existing_rows
            }
            number = 2
            suggested_name = f"{stem} ({number}){suffix}"
            while suggested_name.casefold() in used_names:
                number += 1
                suggested_name = f"{stem} ({number}){suffix}"
            raise KnowledgeDuplicateFilenameError([{
                "path": str(target_name), "file_name": Path(str(target_name)).name,
                "topic_id": topic_id, "topic_name": str(topic_name),
                "existing_path": str(duplicate["source_path"]),
                "suggested_name": suggested_name,
            }])
        library_order = connection.execute(
            "SELECT COALESCE(MAX(sort_order),-10)+10 FROM library_documents WHERE library_id=?",
            (library_id,),
        ).fetchone()[0]
        connection.execute(
            "INSERT OR IGNORE INTO library_documents(library_id,document_id,added_at,sort_order,is_root_reference) "
            "VALUES(?,?,?,?,?)",
            (library_id, document_id, _now(), library_order, 1 if topic_id is None else 0),
        )
        if topic_id is None:
            connection.execute(
                "UPDATE library_documents SET is_root_reference=1 WHERE library_id=? AND document_id=?",
                (library_id, document_id),
            )
        else:
            topic_order = connection.execute(
                "SELECT COALESCE(MAX(sort_order),-10)+10 FROM topic_documents WHERE topic_id=?",
                (topic_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT OR IGNORE INTO topic_documents(topic_id,document_id,added_at,sort_order) "
                "VALUES(?,?,?,?)",
                (topic_id, document_id, _now(), topic_order),
            )

    def add_document_reference(self, library_id: str, document_id: str, topic_id: str | None = None) -> None:
        with self._connection() as connection:
            self._add_document_reference_with_connection(
                connection, library_id, document_id, topic_id
            )

    def remove_document_reference(
        self, document_id: str, library_id: str, source_topic_id: str | None = None,
        remove_root_reference: bool = False,
    ) -> dict[str, Any]:
        """Remove one placement from a library, deleting global metadata only when unreferenced.

        Original PDF/TXT files are never deleted. If the document is referenced by
        another topic or library, its vectors and metadata remain available.
        """
        with self._connection() as connection:
            document = connection.execute(
                "SELECT * FROM documents WHERE id=?", (document_id,)
            ).fetchone()
            if document is None:
                raise KeyError("Document not found.")
            if not connection.execute(
                "SELECT 1 FROM library_documents WHERE library_id=? AND document_id=?",
                (library_id, document_id),
            ).fetchone():
                raise KeyError("Document is not in this library.")
            if remove_root_reference:
                root_reference = connection.execute(
                    "SELECT is_root_reference FROM library_documents WHERE library_id=? AND document_id=?",
                    (library_id, document_id),
                ).fetchone()
                if not root_reference or not root_reference["is_root_reference"]:
                    raise KeyError("Document has no explicit root placement in this library.")
                connection.execute(
                    "UPDATE library_documents SET is_root_reference=0 WHERE library_id=? AND document_id=?",
                    (library_id, document_id),
                )
                remaining_topic_ref = connection.execute(
                    "SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                    "WHERE t.library_id=? AND td.document_id=? LIMIT 1", (library_id, document_id),
                ).fetchone()
                if remaining_topic_ref:
                    return {"removed_from_library": False, "removed_from_topic": False,
                            "removed_from_root": True, "document_deleted": False,
                            "active_index_version": document["active_index_version"]}
                connection.execute(
                    "DELETE FROM library_documents WHERE library_id=? AND document_id=?",
                    (library_id, document_id),
                )
            elif source_topic_id:
                if not connection.execute(
                    "SELECT 1 FROM topics WHERE id=? AND library_id=?",
                    (source_topic_id, library_id),
                ).fetchone():
                    raise KeyError("Topic not found in this library.")
                if not connection.execute(
                    "SELECT 1 FROM topic_documents WHERE topic_id=? AND document_id=?",
                    (source_topic_id, document_id),
                ).fetchone():
                    raise KeyError("Document is no longer in this topic.")
                connection.execute(
                    "DELETE FROM topic_documents WHERE topic_id=? AND document_id=?",
                    (source_topic_id, document_id),
                )
                remaining_topic_ref = connection.execute(
                    "SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                    "WHERE t.library_id=? AND td.document_id=? LIMIT 1",
                    (library_id, document_id),
                ).fetchone()
                root_reference = connection.execute(
                    "SELECT is_root_reference FROM library_documents WHERE library_id=? AND document_id=?",
                    (library_id, document_id),
                ).fetchone()
                if remaining_topic_ref or (root_reference and root_reference["is_root_reference"]):
                    return {"removed_from_library": False, "removed_from_topic": True,
                            "document_deleted": False, "active_index_version": document["active_index_version"]}
            else:
                connection.execute(
                    "DELETE FROM topic_documents WHERE document_id=? AND topic_id IN "
                    "(SELECT id FROM topics WHERE library_id=?)", (document_id, library_id)
                )
            connection.execute(
                "DELETE FROM library_documents WHERE library_id=? AND document_id=?",
                (library_id, document_id),
            )
            other_refs = connection.execute(
                "SELECT COUNT(*) AS n FROM library_documents WHERE document_id=?", (document_id,)
            ).fetchone()["n"]
            if other_refs:
                return {"removed_from_library": True, "removed_from_topic": bool(source_topic_id),
                        "document_deleted": False, "active_index_version": document["active_index_version"]}
            connection.execute(
                "DELETE FROM chat_knowledge_selection WHERE item_type='document' AND item_id=?",
                (document_id,),
            )
            connection.execute(
                "DELETE FROM retrieval_context_selection WHERE item_type='document' AND item_id=?",
                (document_id,),
            )
            for source_path in {str(document["source_path"] or ""), str(document["text_path"] or "")}:
                if source_path:
                    connection.execute(
                        "DELETE FROM imported_sources WHERE path=? AND NOT EXISTS ("
                        "SELECT 1 FROM documents WHERE id<>? AND (source_path=? OR text_path=?))",
                        (source_path, document_id, source_path, source_path),
                    )
            connection.execute("DELETE FROM documents WHERE id=?", (document_id,))
            return {"removed_from_library": True, "removed_from_topic": bool(source_topic_id),
                    "document_deleted": True, "active_index_version": document["active_index_version"]}

    def transfer_document(
        self,
        document_id: str,
        library_id: str,
        target_topic_id: str | None,
        source_topic_id: str | None = None,
        copy_item: bool = False,
        insert_before_document_id: str | None = None,
    ) -> None:
        """Move/copy a document reference and preserve its position in the target list.

        Only relationship rows are changed; source files and vector indexes are untouched.
        ``insert_before_document_id`` is an optional ordering anchor within the target list.
        """
        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM documents WHERE id=?", (document_id,)).fetchone():
                raise KeyError("Document not found.")
            target_library = connection.execute(
                "SELECT embedder_id FROM libraries WHERE id=?", (library_id,)
            ).fetchone()
            if not target_library:
                raise KeyError("Library not found.")
            source_embedder_ids = {
                str(row["embedder_id"]) if row["embedder_id"] is not None else ""
                for row in connection.execute(
                    "SELECT DISTINCT l.embedder_id FROM library_documents ld "
                    "JOIN libraries l ON l.id=ld.library_id WHERE ld.document_id=?",
                    (document_id,),
                ).fetchall()
            }
            target_embedder_id = str(target_library["embedder_id"] or "")
            already_in_target = bool(connection.execute(
                "SELECT 1 FROM library_documents WHERE library_id=? AND document_id=?",
                (library_id, document_id),
            ).fetchone())
            if (not already_in_target and source_embedder_ids
                    and source_embedder_ids != {target_embedder_id}):
                raise ValueError(
                    "Files cannot be moved or copied between libraries with different embedders. "
                    "Use the library-copy workflow to re-embed the selected source files."
                )
            if target_topic_id and not connection.execute(
                "SELECT 1 FROM topics WHERE id=? AND library_id=?", (target_topic_id, library_id)
            ).fetchone():
                raise KeyError("Target topic not found.")
            if source_topic_id and not connection.execute(
                "SELECT 1 FROM topics WHERE id=? AND library_id=?", (source_topic_id, library_id)
            ).fetchone():
                raise KeyError("Source topic not found in this library.")
            if insert_before_document_id == document_id:
                return

            library_order = connection.execute(
                "SELECT COALESCE(MAX(sort_order),-10)+10 FROM library_documents WHERE library_id=?",
                (library_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT OR IGNORE INTO library_documents(library_id,document_id,added_at,sort_order,is_root_reference) "
                "VALUES(?,?,?,?,0)", (library_id, document_id, _now(), library_order),
            )

            if target_topic_id:
                if insert_before_document_id and not connection.execute(
                    "SELECT 1 FROM topic_documents WHERE topic_id=? AND document_id=?",
                    (target_topic_id, insert_before_document_id),
                ).fetchone():
                    raise ValueError("The target file is not in the destination topic.")
                connection.execute(
                    "INSERT OR IGNORE INTO topic_documents(topic_id,document_id,added_at,sort_order) "
                    "VALUES(?,?,?,0)", (target_topic_id, document_id, _now()),
                )
                destination_rows = connection.execute(
                    "SELECT document_id FROM topic_documents WHERE topic_id=? AND document_id<>? "
                    "ORDER BY sort_order,document_id", (target_topic_id, document_id),
                ).fetchall()
                ordered_ids = [row["document_id"] for row in destination_rows]
                insert_at = ordered_ids.index(insert_before_document_id) if insert_before_document_id in ordered_ids else len(ordered_ids)
                ordered_ids.insert(insert_at, document_id)
                for order, ordered_id in enumerate(ordered_ids, start=1):
                    connection.execute(
                        "UPDATE topic_documents SET sort_order=? WHERE topic_id=? AND document_id=?",
                        (order * 10, target_topic_id, ordered_id),
                    )
                if not copy_item and source_topic_id is None:
                    connection.execute(
                        "UPDATE library_documents SET is_root_reference=0 WHERE library_id=? AND document_id=?",
                        (library_id, document_id),
                    )
            else:
                # Root is an explicit placement as well as a library membership.
                connection.execute(
                    "UPDATE library_documents SET is_root_reference=1 WHERE library_id=? AND document_id=?",
                    (library_id, document_id),
                )
                # Dropping into the library root removes only the source placement.
                if insert_before_document_id and not connection.execute(
                    "SELECT 1 FROM library_documents WHERE library_id=? AND document_id=? AND is_root_reference=1",
                    (library_id, insert_before_document_id),
                ).fetchone():
                    raise ValueError("The target file is not in the library root.")
                destination_rows = connection.execute(
                    "SELECT document_id FROM library_documents WHERE library_id=? AND is_root_reference=1 "
                    "AND document_id<>? ORDER BY sort_order,document_id", (library_id, document_id),
                ).fetchall()
                ordered_ids = [row["document_id"] for row in destination_rows]
                insert_at = ordered_ids.index(insert_before_document_id) if insert_before_document_id in ordered_ids else len(ordered_ids)
                ordered_ids.insert(insert_at, document_id)
                for order, ordered_id in enumerate(ordered_ids, start=1):
                    connection.execute(
                        "UPDATE library_documents SET sort_order=? WHERE library_id=? AND document_id=?",
                        (order * 10, library_id, ordered_id),
                    )

            if not copy_item and source_topic_id and source_topic_id != target_topic_id:
                connection.execute(
                    "DELETE FROM topic_documents WHERE topic_id=? AND document_id=?",
                    (source_topic_id, document_id),
                )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            return self._dict(connection.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone())

    def list_documents_for_embedder_refresh(
        self, embedder_id: str, *, fallback_library_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List every source belonging to the target embedder and its saved chunk profiles.

        In registry mode the vector database is shared by every library assigned
        to the same embedder. In non-registry mode membership is scoped to the
        selected library, while profile lookup still uses the active model identity.
        """
        identity = str(embedder_id or "").strip()
        if fallback_library_id:
            membership_sql = (
                "EXISTS(SELECT 1 FROM library_documents ld WHERE ld.document_id=d.id AND ld.library_id=?) "
                "OR EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "WHERE td.document_id=d.id AND t.library_id=?)"
            )
            membership_params: tuple[Any, ...] = (str(fallback_library_id), str(fallback_library_id))
        elif identity:
            membership_sql = (
                "EXISTS(SELECT 1 FROM library_documents ld JOIN libraries l ON l.id=ld.library_id "
                "WHERE ld.document_id=d.id AND l.embedder_id=?) OR "
                "EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "JOIN libraries l ON l.id=t.library_id WHERE td.document_id=d.id AND l.embedder_id=?)"
            )
            membership_params = (identity, identity)
        else:
            raise ValueError("An embedder identity or library ID is required to list refresh sources.")

        with self._connection() as connection:
            rows = connection.execute(
                "SELECT d.*,p.chunker_version AS refresh_chunker_version,"
                "p.chunk_size AS refresh_chunk_size,p.chunk_overlap AS refresh_chunk_overlap,"
                "p.index_status AS refresh_profile_status,p.active_index_version AS refresh_index_version,"
                "p.updated_at AS refresh_profile_updated_at "
                "FROM documents d LEFT JOIN document_index_profiles p "
                "ON p.document_id=d.id AND p.embedding_model=? "
                f"WHERE {membership_sql} ORDER BY d.source_path COLLATE NOCASE,p.updated_at DESC",
                (identity, *membership_params),
            ).fetchall()

        documents: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = dict(row)
            document_id = str(item["id"])
            target = documents.setdefault(document_id, {
                key: value for key, value in item.items()
                if not key.startswith("refresh_")
            })
            if item.get("refresh_chunk_size") is None or item.get("refresh_chunk_overlap") is None:
                continue
            try:
                size = int(item["refresh_chunk_size"])
                overlap = int(item["refresh_chunk_overlap"])
            except (TypeError, ValueError):
                continue
            if size < 1 or overlap < 0 or overlap >= size:
                continue
            pair = (size, overlap)
            profiles = target.setdefault("refresh_chunk_profiles", [])
            if not any((profile["chunk_size"], profile["chunk_overlap"]) == pair for profile in profiles):
                profiles.append({
                    "chunk_size": size,
                    "chunk_overlap": overlap,
                    "chunker_version": str(item.get("refresh_chunker_version") or ""),
                })
        for item in documents.values():
            item["refresh_chunk_profiles"] = sorted(
                item.get("refresh_chunk_profiles", []),
                key=lambda profile: (profile["chunk_size"], profile["chunk_overlap"]),
            )
        return sorted(documents.values(), key=lambda item: str(item.get("source_path") or "").casefold())

    def get_document_by_path(self, source_path: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            return self._dict(connection.execute("SELECT * FROM documents WHERE source_path=?", (str(Path(source_path).resolve()),)).fetchone())

    def upsert_document_pending(self, source_path: str, source_type: str, text_path: str,
                                pdf_path: str | None, file_hash: str, stat: os.stat_result,
                                embed_model: str, source_sha256: str = "") -> tuple[str, dict[str, Any] | None]:
        document_id = _stable_document_id(source_path)
        previous = self.get_document(document_id)
        now = _now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO documents(id,source_path,source_type,original_pdf_path,text_path,sha256,source_sha256,file_size,modified_ns,"
                "pdf_modified_ns,parser_version,embedding_model,index_status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "source_type=excluded.source_type,original_pdf_path=excluded.original_pdf_path,text_path=excluded.text_path,"
                "sha256=excluded.sha256,source_sha256=excluded.source_sha256,file_size=excluded.file_size,modified_ns=excluded.modified_ns,"
                "pdf_modified_ns=excluded.pdf_modified_ns,parser_version=excluded.parser_version,"
                "embedding_model=excluded.embedding_model,index_status='indexing',last_error=NULL,updated_at=excluded.updated_at",
                (document_id, str(Path(source_path).resolve()), source_type, pdf_path, str(Path(text_path).resolve()),
                 file_hash, str(source_sha256 or file_hash), stat.st_size, stat.st_mtime_ns,
                 Path(pdf_path).stat().st_mtime_ns if pdf_path and Path(pdf_path).exists() else 0,
                 PARSER_VERSION if pdf_path else None, embed_model, "indexing", now, now),
            )
        return document_id, previous

    def record_parsed_document(
        self, source_path: str, text_path: str, library_id: str, topic_id: str | None,
        pdf_path: str | None = None, parser_config_hash: str = "",
        parsed_sha256: str | None = None, source_sha256: str | None = None,
        add_reference: bool = True,
    ) -> str:
        """Persist successful PDF conversion without claiming vectors are indexed."""
        source = Path(source_path).resolve()
        text_file = Path(text_path).resolve()
        stat = text_file.stat()
        text_hash = parsed_sha256 or _sha256_file(text_file)
        source_hash = source_sha256 or _sha256_file(source)
        document_id = _stable_document_id(str(source))
        now = _now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO documents(id,source_path,source_type,original_pdf_path,text_path,sha256,source_sha256,file_size,"
                "modified_ns,pdf_modified_ns,parser_version,parse_status,parsed_sha256,parsed_at,"
                "parser_config_hash,index_status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET source_type=excluded.source_type,"
                "original_pdf_path=excluded.original_pdf_path,text_path=excluded.text_path,"
                "sha256=excluded.sha256,source_sha256=excluded.source_sha256,file_size=excluded.file_size,modified_ns=excluded.modified_ns,"
                "pdf_modified_ns=excluded.pdf_modified_ns,parser_version=excluded.parser_version,"
                "parse_status='ready',parsed_sha256=excluded.parsed_sha256,parsed_at=excluded.parsed_at,"
                "parser_config_hash=excluded.parser_config_hash,"
                "index_status=CASE WHEN active_index_version IS NOT NULL "
                "AND active_sha256<>excluded.parsed_sha256 THEN 'stale' ELSE index_status END,"
                "updated_at=excluded.updated_at",
                (document_id, str(source), "pdf", str(Path(pdf_path or source).resolve()), str(text_file),
                 text_hash, source_hash, stat.st_size, stat.st_mtime_ns,
                 Path(pdf_path or source).stat().st_mtime_ns if Path(pdf_path or source).exists() else 0,
                 PARSER_VERSION, "ready", text_hash, now, parser_config_hash, "pending", now, now),
            )
            if add_reference:
                self._add_document_reference_with_connection(connection, library_id, document_id, topic_id)
        return document_id

    def mark_document_ready(self, document_id: str, index_version: str, chunk_count: int, dim: int,
                            file_hash: str, embed_model: str,
                            chunker_version: str = CHUNKER_VERSION) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE documents SET active_index_version=?,chunk_count=?,embedding_dim=?,sha256=?,embedding_model=?,"
                "active_sha256=?,active_embedding_model=?,active_chunker_version=?,"
                "index_status='ready',last_error=NULL,updated_at=? WHERE id=?",
                (index_version, chunk_count, dim, file_hash, embed_model, file_hash, embed_model,
                 chunker_version, _now(), document_id),
            )

    def mark_document_error(self, document_id: str, message: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE documents SET index_status='error',last_error=?,updated_at=? WHERE id=?",
                (message[:2000], _now(), document_id),
            )

    def mark_document_cancelled(self, document_id: str) -> None:
        """Leave never-indexed documents pending when an indexing job is stopped."""
        with self._connection() as connection:
            connection.execute(
                "UPDATE documents SET index_status='pending',last_error='Embedding cancelled by user',updated_at=? "
                "WHERE id=? AND active_index_version IS NULL",
                (_now(), document_id),
            )
