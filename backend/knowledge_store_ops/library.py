"""Library operations for KnowledgeStore."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any
from ..embedder_registry import _embedder_display_name
from ..knowledge_common import _now


class LibraryOperations:
    """Provide library operations to KnowledgeStore."""

    @staticmethod
    def _expanded_embedder_name(model_name: str, model_path: str, metadata_value: Any) -> str:
        """Expand legacy 18-character labels using stored GGUF metadata or filename."""
        metadata: dict[str, Any] = {}
        if isinstance(metadata_value, dict):
            metadata = metadata_value
        elif isinstance(metadata_value, str):
            try:
                decoded = json.loads(metadata_value)
                metadata = decoded if isinstance(decoded, dict) else {}
            except (TypeError, json.JSONDecodeError):
                metadata = {}

        candidate = (
            metadata.get("general.name")
            or metadata.get("model_name_metadata")
            or metadata.get("model_name")
        )
        nested = metadata.get("metadata")
        if not candidate and isinstance(nested, dict):
            candidate = nested.get("general.name") or nested.get("model_name_metadata")
        if not candidate:
            candidate = Path(str(model_path or "embedder.gguf")).stem
        return _embedder_display_name(candidate or model_name, Path(str(model_path or "embedder.gguf")))

    def register_embedder(self, record: dict[str, Any]) -> dict[str, Any]:
        """Persist a fingerprint- and configuration-addressed embedder."""
        required = (
            "id", "model_name", "model_path", "file_fingerprint", "file_size",
            "config_sha256", "config_json", "metadata_json", "database_name",
        )
        if any(record.get(key) is None or str(record.get(key)).strip() == "" for key in required):
            raise ValueError("Embedder registration is missing required identity metadata.")
        fingerprint = str(record["file_fingerprint"]).casefold()
        file_size = int(record["file_size"])
        if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
            raise ValueError("Embedder file fingerprint must be a SHA-256 hex digest.")
        if file_size < 0:
            raise ValueError("Embedder file size cannot be negative.")

        now = _now()
        with self._connection() as connection:
            # First reuse a previously registered copy of the same model/config.
            existing = connection.execute(
                "SELECT * FROM embedders WHERE file_fingerprint=? AND file_size=? "
                "AND config_sha256=? ORDER BY created_at LIMIT 1",
                (fingerprint, file_size, record["config_sha256"]),
            ).fetchone()

            # Upgrade an older full-SHA registration in place when its path and
            # embedding configuration still identify the same registered model.
            # Keeping id/database_name preserves library assignments and vectors.
            if existing is None:
                existing = connection.execute(
                    "SELECT * FROM embedders WHERE COALESCE(file_fingerprint,'')='' "
                    "AND model_path=? AND config_sha256=? ORDER BY created_at LIMIT 1",
                    (record["model_path"], record["config_sha256"]),
                ).fetchone()

            if existing is not None:
                embedder_id = str(existing["id"])
                database_name = str(existing["database_name"])
                connection.execute(
                    "UPDATE embedders SET model_name=?,model_path=?,file_fingerprint=?,file_size=?,"
                    "config_json=?,metadata_json=?,metadata_embedding_length=COALESCE(?,metadata_embedding_length),"
                    "updated_at=? WHERE id=?",
                    (
                        record["model_name"], record["model_path"], fingerprint, file_size,
                        record["config_json"], record["metadata_json"],
                        record.get("metadata_embedding_length"), now, embedder_id,
                    ),
                )
                return self.get_embedder(embedder_id) or {}

            existing_id = connection.execute(
                "SELECT file_fingerprint,file_size,config_sha256 FROM embedders WHERE id=?",
                (record["id"],),
            ).fetchone()
            if existing_id and (
                existing_id["file_fingerprint"] != fingerprint
                or int(existing_id["file_size"] or 0) != file_size
                or existing_id["config_sha256"] != record["config_sha256"]
            ):
                raise RuntimeError("Embedder identity collision detected.")

            insert_columns = [
                "id", "model_name", "model_path", "file_fingerprint", "file_size",
                "config_sha256", "config_json", "metadata_json", "metadata_embedding_length",
                "database_name", "created_at", "updated_at",
            ]
            insert_values = [
                record["id"], record["model_name"], record["model_path"], fingerprint, file_size,
                record["config_sha256"], record["config_json"], record["metadata_json"],
                record.get("metadata_embedding_length"), record["database_name"], now, now,
            ]
            placeholders = ",".join("?" for _ in insert_columns)
            connection.execute(
                f"INSERT INTO embedders({','.join(insert_columns)}) VALUES({placeholders})",
                insert_values,
            )
        return self.get_embedder(str(record["id"])) or {}

    def update_embedder_file_identity(
        self, embedder_id: str, file_fingerprint: str, file_size: int,
    ) -> dict[str, Any] | None:
        """Upgrade one legacy registration without changing its library identity."""
        fingerprint = str(file_fingerprint).casefold()
        size = int(file_size)
        if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
            raise ValueError("Embedder file fingerprint must be a SHA-256 hex digest.")
        if size < 0:
            raise ValueError("Embedder file size cannot be negative.")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT file_fingerprint,file_size FROM embedders WHERE id=?", (str(embedder_id),)
            ).fetchone()
            if row is None:
                raise KeyError("Embedder registration not found.")
            stored = str(row["file_fingerprint"] or "").casefold()
            stored_size = int(row["file_size"] or 0)
            if stored and (stored != fingerprint or stored_size != size):
                raise ValueError("The registered embedder fingerprint does not match the selected GGUF.")
            connection.execute(
                "UPDATE embedders SET file_fingerprint=?,file_size=?,updated_at=? WHERE id=?",
                (fingerprint, size, _now(), str(embedder_id)),
            )
        return self.get_embedder(str(embedder_id))

    def preview_embedder_unregistration(self, embedder_id: str) -> dict[str, Any]:
        """Summarize every metadata record owned by an embedder before deletion."""
        with self._connection() as connection:
            embedder = connection.execute(
                "SELECT id,model_name,model_path,database_name FROM embedders WHERE id=?",
                (str(embedder_id),),
            ).fetchone()
            if embedder is None:
                raise KeyError("Embedder registration not found.")
            libraries = connection.execute(
                "SELECT id,name FROM libraries WHERE embedder_id=? ORDER BY name COLLATE NOCASE",
                (str(embedder_id),),
            ).fetchall()
            library_ids = [str(row["id"]) for row in libraries]
            topic_rows = connection.execute(
                "SELECT id,name,updated_at FROM topics WHERE library_id IN "
                "(SELECT id FROM libraries WHERE embedder_id=?) ORDER BY id",
                (str(embedder_id),),
            ).fetchall()
            topics = len(topic_rows)
            documents = connection.execute(
                "SELECT DISTINCT d.id,d.sha256,d.updated_at FROM documents d WHERE "
                "EXISTS(SELECT 1 FROM library_documents ld JOIN libraries l ON l.id=ld.library_id "
                "WHERE ld.document_id=d.id AND l.embedder_id=?) OR "
                "EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "JOIN libraries l ON l.id=t.library_id WHERE td.document_id=d.id AND l.embedder_id=?)",
                (str(embedder_id), str(embedder_id)),
            ).fetchall()
            document_ids = [str(row["id"]) for row in documents]
            shared_count = 0
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                shared_count = int(connection.execute(
                    "SELECT COUNT(DISTINCT d.id) FROM documents d WHERE d.id IN (" + placeholders + ") AND ("
                    "EXISTS(SELECT 1 FROM library_documents ld JOIN libraries l ON l.id=ld.library_id "
                    "WHERE ld.document_id=d.id AND (l.embedder_id IS NULL OR l.embedder_id<>?)) OR "
                    "EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                    "JOIN libraries l ON l.id=t.library_id WHERE td.document_id=d.id "
                    "AND (l.embedder_id IS NULL OR l.embedder_id<>?)))",
                    (*document_ids, str(embedder_id), str(embedder_id)),
                ).fetchone()[0])
            profile_rows = connection.execute(
                "SELECT document_id,chunker_version,active_index_version,sha256,chunk_count,"
                "embedding_dim,index_status,updated_at FROM document_index_profiles "
                "WHERE embedding_model=? ORDER BY document_id,chunker_version",
                (str(embedder_id),),
            ).fetchall()
            profiles = {
                "profile_count": len(profile_rows),
                "chunk_count": sum(int(row["chunk_count"] or 0) for row in profile_rows),
            }
            chat_profile_rows = connection.execute(
                "SELECT chat_id,document_id,chunker_version,selected,updated_at "
                "FROM chat_knowledge_profiles WHERE embedding_model=? ORDER BY chat_id,document_id,chunker_version",
                (str(embedder_id),),
            ).fetchall()
            chat_configs_rows = connection.execute(
                "SELECT chat_id,library_id,updated_at FROM chat_knowledge_config WHERE library_id IN "
                "(SELECT id FROM libraries WHERE embedder_id=?) ORDER BY chat_id",
                (str(embedder_id),),
            ).fetchall()
        default_library_linked = any(library_id == "default" for library_id in library_ids)
        scope = {
            "embedder_id": str(embedder["id"]),
            "database_name": str(embedder["database_name"]),
            "model_path": str(embedder["model_path"]),
            "libraries": [(str(row["id"]), str(row["name"])) for row in libraries],
            "topics": [(str(row["id"]), str(row["name"]), str(row["updated_at"])) for row in topic_rows],
            "documents": [
                (str(row["id"]), str(row["sha256"]), str(row["updated_at"])) for row in documents
            ],
            "index_profiles": [
                tuple(str(row[key]) for key in (
                    "document_id", "chunker_version", "active_index_version", "sha256",
                    "chunk_count", "embedding_dim", "index_status", "updated_at",
                )) for row in profile_rows
            ],
            "chat_profiles": [
                tuple(str(row[key]) for key in (
                    "chat_id", "document_id", "chunker_version", "selected", "updated_at",
                )) for row in chat_profile_rows
            ],
            "chat_configs": [
                (str(row["chat_id"]), str(row["library_id"]), str(row["updated_at"]))
                for row in chat_configs_rows
            ],
        }
        confirmation_scope_token = hashlib.sha256(
            json.dumps(scope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "embedder_id": str(embedder["id"]),
            "model_name": str(embedder["model_name"]),
            "model_path": str(embedder["model_path"]),
            "database_name": str(embedder["database_name"]),
            "library_count": len(library_ids),
            "deleted_library_count": sum(library_id != "default" for library_id in library_ids),
            "default_library_will_be_reset": default_library_linked,
            "libraries": [{"id": str(row["id"]), "name": str(row["name"])} for row in libraries],
            "topic_count": int(topics or 0),
            "document_count": len(document_ids),
            "shared_document_count": shared_count,
            "orphaned_document_count": max(0, len(document_ids) - shared_count),
            "index_profile_count": int(profiles["profile_count"] or 0),
            "indexed_chunk_count": int(profiles["chunk_count"] or 0),
            "chat_profile_count": len(chat_profile_rows),
            "chat_config_count": len(chat_configs_rows),
            "requires_confirmation": bool(document_ids),
            "_confirmation_scope_token": confirmation_scope_token,
        }

    def unregister_embedder(self, embedder_id: str, *, confirm: bool = False) -> dict[str, Any]:
        """Delete an embedder and all profile metadata, retaining shared documents."""
        embedder_id = str(embedder_id)
        with self._connection() as connection:
            embedder = connection.execute(
                "SELECT id,model_name,database_name FROM embedders WHERE id=?", (embedder_id,)
            ).fetchone()
            if embedder is None:
                raise KeyError("Embedder registration not found.")

            library_rows = connection.execute(
                "SELECT id FROM libraries WHERE embedder_id=?", (embedder_id,)
            ).fetchall()
            library_ids = [str(row["id"]) for row in library_rows]
            chat_ids: list[str] = []
            if library_ids:
                library_placeholders = ",".join("?" for _ in library_ids)
                chat_ids = [str(row["chat_id"]) for row in connection.execute(
                    "SELECT chat_id FROM chat_knowledge_config WHERE library_id IN ("
                    + library_placeholders + ")", library_ids,
                ).fetchall()]
            topic_rows = connection.execute(
                "SELECT id FROM topics WHERE library_id IN "
                "(SELECT id FROM libraries WHERE embedder_id=?)", (embedder_id,),
            ).fetchall()
            topic_ids = [str(row["id"]) for row in topic_rows]
            linked_rows = connection.execute(
                "SELECT DISTINCT d.id FROM documents d WHERE "
                "EXISTS(SELECT 1 FROM library_documents ld JOIN libraries l ON l.id=ld.library_id "
                "WHERE ld.document_id=d.id AND l.embedder_id=?) OR "
                "EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "JOIN libraries l ON l.id=t.library_id WHERE td.document_id=d.id AND l.embedder_id=?)",
                (embedder_id, embedder_id),
            ).fetchall()
            linked_document_ids = [str(row["id"]) for row in linked_rows]
            if linked_document_ids and not confirm:
                raise PermissionError(
                    "Unregistering this embedder will permanently delete its libraries, indexed documents "
                    "and vector database. Explicit confirmation is required."
                )

            if topic_ids:
                placeholders = ",".join("?" for _ in topic_ids)
                connection.execute(
                    "DELETE FROM chat_knowledge_selection WHERE item_type='topic' "
                    f"AND item_id IN ({placeholders})", topic_ids,
                )
                connection.execute(
                    "DELETE FROM retrieval_context_selection WHERE item_type='topic' "
                    f"AND item_id IN ({placeholders})", topic_ids,
                )
            if library_ids:
                library_placeholders = ",".join("?" for _ in library_ids)
                connection.execute(
                    "DELETE FROM retrieval_context_selection WHERE context_id IN "
                    f"(SELECT id FROM retrieval_contexts WHERE library_id IN ({library_placeholders}))",
                    library_ids,
                )
                connection.execute(
                    "DELETE FROM retrieval_context_profiles WHERE context_id IN "
                    f"(SELECT id FROM retrieval_contexts WHERE library_id IN ({library_placeholders}))",
                    library_ids,
                )
            if chat_ids:
                placeholders = ",".join("?" for _ in chat_ids)
                connection.execute(
                    f"DELETE FROM chat_knowledge_selection WHERE chat_id IN ({placeholders})", chat_ids,
                )
                connection.execute(
                    f"DELETE FROM chat_knowledge_profiles WHERE chat_id IN ({placeholders})", chat_ids,
                )
            if library_ids:
                placeholders = ",".join("?" for _ in library_ids)
                connection.execute(
                    f"DELETE FROM retrieval_runs WHERE library_id IN ({placeholders})", library_ids,
                )
            # Keep the built-in starter library as an empty, unassigned target
            # for the next registered embedder. Its old contents and topics are
            # still removed as part of this profile's destructive cleanup.
            default_library_reset = "default" in library_ids
            if default_library_reset:
                connection.execute("DELETE FROM topics WHERE library_id='default'")
                connection.execute("DELETE FROM library_documents WHERE library_id='default'")
                connection.execute(
                    "UPDATE chat_knowledge_config SET library_id=NULL WHERE library_id='default'"
                )
                connection.execute(
                    "UPDATE libraries SET name='Default Library',embedder_id=NULL,updated_at=? WHERE id='default'",
                    (_now(),),
                )
            connection.execute(
                "DELETE FROM libraries WHERE embedder_id=? AND id<>'default'", (embedder_id,),
            )
            connection.execute(
                "DELETE FROM document_index_profiles WHERE embedding_model=?", (embedder_id,),
            )
            connection.execute(
                "DELETE FROM chat_knowledge_profiles WHERE embedding_model=?", (embedder_id,),
            )
            connection.execute(
                "DELETE FROM retrieval_context_profiles WHERE embedding_model=?", (embedder_id,),
            )

            # A document shared with another embedder remains available, but its
            # global compatibility pointer must not refer to the removed profile.
            for document_id in linked_document_ids:
                document = connection.execute(
                    "SELECT active_embedding_model,embedding_model FROM documents WHERE id=?",
                    (document_id,),
                ).fetchone()
                if document is None:
                    continue
                if document["active_embedding_model"] == embedder_id or document["embedding_model"] == embedder_id:
                    alternative = connection.execute(
                        "SELECT embedding_model,chunker_version,active_index_version,sha256,chunk_count,embedding_dim "
                        "FROM document_index_profiles WHERE document_id=? AND index_status='ready' "
                        "AND active_index_version IS NOT NULL ORDER BY updated_at DESC LIMIT 1",
                        (document_id,),
                    ).fetchone()
                    if alternative is None:
                        connection.execute(
                            "UPDATE documents SET embedding_model=NULL,embedding_dim=NULL,active_index_version=NULL,"
                            "active_sha256='',active_embedding_model=NULL,active_chunker_version='',"
                            "chunk_count=0,index_status='pending',updated_at=? WHERE id=?",
                            (_now(), document_id),
                        )
                    else:
                        connection.execute(
                            "UPDATE documents SET embedding_model=?,embedding_dim=?,active_index_version=?,"
                            "sha256=?,active_sha256=?,active_embedding_model=?,active_chunker_version=?,"
                            "chunk_count=?,index_status='ready',updated_at=? WHERE id=?",
                            (alternative["embedding_model"], alternative["embedding_dim"],
                             alternative["active_index_version"], alternative["sha256"],
                             alternative["sha256"], alternative["embedding_model"],
                             alternative["chunker_version"], alternative["chunk_count"],
                             _now(), document_id),
                        )

            orphan_ids = self._orphan_document_ids_locked(connection)
            deleted_documents = self._delete_document_records_locked(connection, orphan_ids)

            # Clear only pointers that reference this profile; other model settings
            # and all unrelated embedder registrations remain untouched.
            active_settings = {
                "active_embedder_id": embedder_id,
                "active_library_id": None,
                "embedder_path": str(connection.execute(
                    "SELECT model_path FROM embedders WHERE id=?", (embedder_id,),
                ).fetchone()[0]),
            }
            for key, deleted_value in active_settings.items():
                setting = connection.execute(
                    "SELECT value FROM model_settings WHERE key=?", (key,),
                ).fetchone()
                if setting is None:
                    continue
                try:
                    current_value = json.loads(setting["value"])
                except (TypeError, json.JSONDecodeError):
                    current_value = setting["value"]
                should_clear = current_value == deleted_value
                if key == "active_library_id":
                    should_clear = current_value in library_ids
                if key == "embedder_path":
                    should_clear = str(current_value or "") == str(deleted_value)
                if should_clear:
                    connection.execute("DELETE FROM model_settings WHERE key=?", (key,))

            connection.execute("DELETE FROM embedders WHERE id=?", (embedder_id,))

        return {
            "deleted": True,
            "embedder_id": embedder_id,
            "model_name": str(embedder["model_name"]),
            "database_name": str(embedder["database_name"]),
            "deleted_libraries": sum(library_id != "default" for library_id in library_ids),
            "reset_default_library": "default" in library_ids,
            "deleted_topics": len(topic_ids),
            "deleted_documents": deleted_documents,
            "retained_shared_documents": max(0, len(linked_document_ids) - deleted_documents),
            "orphaned_document_ids": orphan_ids,
        }

    def get_embedder(self, embedder_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM embedders WHERE id=?", (embedder_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        try:
            result["config"] = json.loads(result.pop("config_json"))
        except (TypeError, json.JSONDecodeError):
            result["config"] = {}
        try:
            result["metadata"] = json.loads(result.pop("metadata_json"))
        except (TypeError, json.JSONDecodeError):
            result["metadata"] = {}
        result["model_name"] = self._expanded_embedder_name(
            str(result.get("model_name") or ""),
            str(result.get("model_path") or ""),
            result.get("metadata"),
        )
        return result

    def update_embedder_model_path(self, embedder_id: str, model_path: str) -> dict[str, Any] | None:
        """Update only the registered GGUF location, preserving its identity metadata."""
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE embedders SET model_path=?,updated_at=? WHERE id=?",
                (str(model_path), _now(), str(embedder_id)),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_embedder(str(embedder_id))

    def list_embedders(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT e.*,COUNT(l.id) AS library_count FROM embedders e "
                "LEFT JOIN libraries l ON l.embedder_id=e.id "
                "GROUP BY e.id ORDER BY e.model_name COLLATE NOCASE"
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            try:
                item["config"] = json.loads(item.pop("config_json"))
            except (TypeError, json.JSONDecodeError):
                item["config"] = {}
            try:
                item["metadata"] = json.loads(item.pop("metadata_json"))
            except (TypeError, json.JSONDecodeError):
                item["metadata"] = {}
            item["model_name"] = self._expanded_embedder_name(
                str(item.get("model_name") or ""),
                str(item.get("model_path") or ""),
                item.get("metadata"),
            )
            results.append(item)
        return results

    def get_library(self, library_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT l.*,e.model_name AS embedder_name,e.model_path AS embedder_path,"
                "e.file_fingerprint AS embedder_fingerprint,e.file_size AS embedder_file_size,e.config_sha256 AS embedder_config_sha256,"
                "e.database_name AS embedder_database,e.embedding_dimension,"
                "e.metadata_json AS embedder_metadata_json "
                "FROM libraries l LEFT JOIN embedders e ON e.id=l.embedder_id WHERE l.id=?",
                (library_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["embedder_name"] = self._expanded_embedder_name(
            str(result.get("embedder_name") or ""),
            str(result.get("embedder_path") or ""),
            result.get("embedder_metadata_json"),
        ) if result.get("embedder_id") else None
        result.pop("embedder_metadata_json", None)
        result["display_name"] = (
            f"{result['name']} · {result['embedder_name']}"
            if result.get("embedder_name") else str(result["name"])
        )
        return result

    def assign_library_embedder(self, library_id: str, embedder_id: str) -> dict[str, Any]:
        """Assign an embedder once; changing an assignment requires a new library."""
        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM embedders WHERE id=?", (embedder_id,)).fetchone():
                raise KeyError("Embedder registration not found.")
            row = connection.execute(
                "SELECT embedder_id FROM libraries WHERE id=?", (library_id,)
            ).fetchone()
            if row is None:
                raise KeyError("Library not found.")
            existing = row["embedder_id"]
            if existing and existing != embedder_id:
                raise ValueError(
                    "A library's embedder is immutable. Create a new library to use another embedder."
                )
            connection.execute(
                "UPDATE libraries SET embedder_id=?,updated_at=? WHERE id=?",
                (embedder_id, _now(), library_id),
            )
        return self.get_library(library_id) or {}

    def embedder_settings(self, embedder_id: str) -> dict[str, str]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT key,value FROM embedder_settings WHERE embedder_id=?", (embedder_id,)
            ).fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def set_embedder_setting(self, embedder_id: str, key: str, value: Any) -> None:
        serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM embedders WHERE id=?", (embedder_id,)).fetchone():
                raise KeyError("Embedder registration not found.")
            connection.execute(
                "INSERT INTO embedder_settings(embedder_id,key,value,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(embedder_id,key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                (embedder_id, key, serialized, _now()),
            )

    def set_embedder_dimension(self, embedder_id: str, dimension: int) -> None:
        if int(dimension) < 1:
            raise ValueError("Embedding dimension must be positive.")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT embedding_dimension FROM embedders WHERE id=?", (embedder_id,)
            ).fetchone()
            if row is None:
                raise KeyError("Embedder registration not found.")
            if row["embedding_dimension"] not in (None, int(dimension)):
                raise ValueError(
                    "The loaded embedder returned a different vector dimension than its registered database. "
                    "Register it with a distinct embedding configuration."
                )
            connection.execute(
                "UPDATE embedders SET embedding_dimension=?,updated_at=? WHERE id=?",
                (int(dimension), _now(), embedder_id),
            )

    def list_libraries(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT l.id,l.name,l.embedder_id,e.model_name AS embedder_name,"
                "e.model_path AS embedder_path,e.file_fingerprint AS embedder_fingerprint,e.file_size AS embedder_file_size,"
                "e.config_sha256 AS embedder_config_sha256,e.database_name AS embedder_database,"
                "e.metadata_json AS embedder_metadata_json,"
                "l.created_at,l.updated_at,"
                "(SELECT COUNT(DISTINCT d.id) FROM documents d WHERE "
                "EXISTS(SELECT 1 FROM library_documents ld WHERE ld.library_id=l.id AND ld.document_id=d.id) "
                "OR EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "WHERE t.library_id=l.id AND td.document_id=d.id)) AS document_count,"
                "(SELECT COUNT(*) FROM topics t WHERE t.library_id=l.id) AS topic_count "
                "FROM libraries l LEFT JOIN embedders e ON e.id=l.embedder_id "
                "ORDER BY l.name COLLATE NOCASE"
            ).fetchall()
        results = [dict(row) for row in rows]
        for item in results:
            if item.get("embedder_id"):
                item["embedder_name"] = self._expanded_embedder_name(
                    str(item.get("embedder_name") or ""),
                    str(item.get("embedder_path") or ""),
                    item.get("embedder_metadata_json"),
                )
            item.pop("embedder_metadata_json", None)
            embedder_name = item.get("embedder_name")
            item["display_name"] = (
                f"{item['name']} · {embedder_name}" if embedder_name else str(item["name"])
            )
        return results

    def default_library_for_embedder(self, embedder_id: str) -> dict[str, Any] | None:
        """Return the active library for this embedder, otherwise the most recently used one."""
        with self._connection() as connection:
            active = connection.execute(
                "SELECT value FROM model_settings WHERE key='active_library_id'"
            ).fetchone()
            active_id = None
            if active is not None:
                try:
                    active_id = json.loads(active["value"])
                except (TypeError, json.JSONDecodeError):
                    active_id = active["value"]
            if active_id:
                row = connection.execute(
                    "SELECT id FROM libraries WHERE id=? AND embedder_id=?",
                    (str(active_id), embedder_id),
                ).fetchone()
                if row is not None:
                    library_id = str(row["id"])
                    return self.get_library(library_id)
            row = connection.execute(
                "SELECT id FROM libraries WHERE embedder_id=? "
                "ORDER BY updated_at DESC,created_at DESC,name COLLATE NOCASE LIMIT 1",
                (embedder_id,),
            ).fetchone()
        return self.get_library(str(row["id"])) if row is not None else None

    def create_library(self, name: str, embedder_id: str | None = None) -> dict[str, Any]:
        name = " ".join(name.split()).strip()
        if not name:
            raise ValueError("Library name cannot be empty.")
        library_id, now = uuid.uuid4().hex, _now()
        with self._connection() as connection:
            if embedder_id and not connection.execute(
                "SELECT 1 FROM embedders WHERE id=?", (embedder_id,)
            ).fetchone():
                raise KeyError("Embedder registration not found.")
            duplicate = connection.execute(
                "SELECT 1 FROM libraries WHERE embedder_id IS ? AND name=? COLLATE NOCASE",
                (embedder_id, name),
            ).fetchone()
            if duplicate:
                raise ValueError("A library with this name already exists for the selected embedder.")
            connection.execute(
                "INSERT INTO libraries(id,name,embedder_id,created_at,updated_at) VALUES(?,?,?,?,?)",
                (library_id, name, embedder_id, now, now),
            )
        return {"id": library_id, "name": name, "embedder_id": embedder_id,
                "created_at": now, "updated_at": now, "document_count": 0, "topic_count": 0}

    def rename_library(self, library_id: str, name: str) -> dict[str, Any]:
        name = " ".join(name.split()).strip()
        if not name:
            raise ValueError("Library name cannot be empty.")
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE libraries SET name=?,updated_at=? WHERE id=?", (name, _now(), library_id)
            )
            if cursor.rowcount == 0:
                raise KeyError("Library not found.")
        return next(item for item in self.list_libraries() if item["id"] == library_id)

    def all_document_ids(self) -> set[str]:
        """Return the document IDs currently owned by SQLite metadata."""
        with self._connection() as connection:
            rows = connection.execute("SELECT id FROM documents").fetchall()
        return {str(row["id"]) for row in rows}

    @staticmethod
    def _orphan_document_ids_locked(connection: sqlite3.Connection) -> list[str]:
        rows = connection.execute(
            "SELECT d.id FROM documents d "
            "WHERE NOT EXISTS (SELECT 1 FROM library_documents ld WHERE ld.document_id=d.id) "
            "AND NOT EXISTS (SELECT 1 FROM topic_documents td WHERE td.document_id=d.id) "
            "ORDER BY d.id"
        ).fetchall()
        return [str(row["id"]) for row in rows]

    @staticmethod
    def _delete_document_records_locked(
        connection: sqlite3.Connection, document_ids: list[str]
    ) -> int:
        """Delete unreferenced metadata while keeping surviving retrieval snapshots."""
        deleted = 0
        for document_id in document_ids:
            retrieval_ids = [row["retrieval_id"] for row in connection.execute(
                "SELECT DISTINCT retrieval_id FROM retrieval_sources WHERE document_id=?",
                (document_id,),
            ).fetchall()]
            connection.execute(
                "DELETE FROM chat_knowledge_selection WHERE item_type='document' AND item_id=?",
                (document_id,),
            )
            document = connection.execute(
                "SELECT source_path,text_path FROM documents WHERE id=?", (document_id,)
            ).fetchone()
            if document is not None:
                for source_path in {str(document["source_path"] or ""), str(document["text_path"] or "")}:
                    if source_path:
                        connection.execute(
                            "DELETE FROM imported_sources WHERE path=? AND NOT EXISTS ("
                            "SELECT 1 FROM documents WHERE id<>? AND (source_path=? OR text_path=?))",
                            (source_path, document_id, source_path, source_path),
                        )
            connection.execute("DELETE FROM documents WHERE id=?", (document_id,))
            deleted += 1
            for retrieval_id in retrieval_ids:
                connection.execute(
                    "UPDATE retrieval_runs SET source_count=("
                    "SELECT COUNT(*) FROM retrieval_sources WHERE retrieval_id=?) WHERE id=?",
                    (retrieval_id, retrieval_id),
                )
        connection.execute(
            "DELETE FROM retrieval_runs WHERE source_count=0 AND NOT EXISTS ("
            "SELECT 1 FROM retrieval_sources rs WHERE rs.retrieval_id=retrieval_runs.id)"
        )
        return deleted

    def delete_library(self, library_id: str) -> dict[str, Any]:
        """Delete one library and collect documents no longer referenced elsewhere.

        Source PDF/TXT files are user-owned and are never removed. Vector rows
        are removed by KnowledgeService after this metadata transaction commits.
        """
        if library_id == "default":
            raise ValueError("The default library cannot be deleted.")
        with self._connection() as connection:
            topic_ids = [row["id"] for row in connection.execute(
                "SELECT id FROM topics WHERE library_id=?", (library_id,)
            ).fetchall()]
            connection.execute(
                "DELETE FROM retrieval_context_selection WHERE context_id IN "
                "(SELECT id FROM retrieval_contexts WHERE library_id=?)", (library_id,),
            )
            connection.execute(
                "DELETE FROM retrieval_context_profiles WHERE context_id IN "
                "(SELECT id FROM retrieval_contexts WHERE library_id=?)", (library_id,),
            )
            cursor = connection.execute("DELETE FROM libraries WHERE id=?", (library_id,))
            if cursor.rowcount == 0:
                raise KeyError("Library not found.")
            if topic_ids:
                placeholders = ",".join("?" for _ in topic_ids)
                connection.execute(
                    f"DELETE FROM chat_knowledge_selection WHERE item_type='topic' AND item_id IN ({placeholders})",
                    topic_ids,
                )
            connection.execute("DELETE FROM retrieval_runs WHERE library_id=?", (library_id,))
            orphan_ids = self._orphan_document_ids_locked(connection)
            deleted_documents = self._delete_document_records_locked(connection, orphan_ids)
        return {
            "deleted": True,
            "library_id": library_id,
            "deleted_topics": len(topic_ids),
            "deleted_documents": deleted_documents,
            "orphaned_document_ids": orphan_ids,
        }

    def clear_library(self, library_id: str) -> dict[str, Any]:
        """Remove all placements and topics while retaining the library itself.

        Original source files are never removed. Documents and their profiles
        are deleted only when no other library references them.
        """
        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM libraries WHERE id=?", (library_id,)).fetchone():
                raise KeyError("Library not found.")
            topic_ids = [row["id"] for row in connection.execute(
                "SELECT id FROM topics WHERE library_id=?", (library_id,)
            ).fetchall()]
            chat_ids = [row["chat_id"] for row in connection.execute(
                "SELECT chat_id FROM chat_knowledge_config WHERE library_id=?", (library_id,)
            ).fetchall()]
            connection.execute(
                "DELETE FROM retrieval_context_selection WHERE context_id IN "
                "(SELECT id FROM retrieval_contexts WHERE library_id=?)", (library_id,),
            )
            connection.execute(
                "DELETE FROM retrieval_context_profiles WHERE context_id IN "
                "(SELECT id FROM retrieval_contexts WHERE library_id=?)", (library_id,),
            )
            connection.execute("DELETE FROM topics WHERE library_id=?", (library_id,))
            connection.execute("DELETE FROM library_documents WHERE library_id=?", (library_id,))
            if topic_ids:
                topic_placeholders = ",".join("?" for _ in topic_ids)
                connection.execute(
                    f"DELETE FROM chat_knowledge_selection WHERE item_type='topic' "
                    f"AND item_id IN ({topic_placeholders})", topic_ids,
                )
            if chat_ids:
                placeholders = ",".join("?" for _ in chat_ids)
                connection.execute(
                    f"DELETE FROM chat_knowledge_selection WHERE chat_id IN ({placeholders})",
                    chat_ids,
                )
                connection.execute(
                    f"DELETE FROM chat_knowledge_profiles WHERE chat_id IN ({placeholders})",
                    chat_ids,
                )
            retrieval_cursor = connection.execute(
                "DELETE FROM retrieval_runs WHERE library_id=?", (library_id,)
            )
            orphan_ids = self._orphan_document_ids_locked(connection)
            deleted_documents = self._delete_document_records_locked(connection, orphan_ids)
        return {
            "cleared": True,
            "library_id": library_id,
            "deleted_topics": len(topic_ids),
            "deleted_documents": deleted_documents,
            "deleted_retrievals": max(0, int(retrieval_cursor.rowcount)),
            "orphaned_document_ids": orphan_ids,
            "reset_chat_count": len(chat_ids),
        }

    def garbage_collect_orphans(
        self, valid_chat_ids: list[str] | set[str] | tuple[str, ...] | None = None,
        *, dry_run: bool = True,
    ) -> dict[str, Any]:
        """Find/remove unreferenced documents and knowledge rows for deleted chats."""
        with self._connection() as connection:
            orphan_documents = self._orphan_document_ids_locked(connection)
            orphan_chats: list[str] = []
            if valid_chat_ids is not None:
                connection.execute("CREATE TEMP TABLE valid_chat_ids (id TEXT PRIMARY KEY)")
                connection.executemany(
                    "INSERT OR IGNORE INTO valid_chat_ids(id) VALUES(?)",
                    [(str(item),) for item in valid_chat_ids if item],
                )
                rows = connection.execute(
                    "SELECT chat_id FROM ("
                    "SELECT chat_id FROM chat_knowledge_config UNION "
                    "SELECT chat_id FROM chat_knowledge_selection UNION "
                    "SELECT chat_id FROM chat_knowledge_profiles UNION "
                    "SELECT chat_id FROM retrieval_runs) "
                    "WHERE chat_id IS NOT NULL AND chat_id NOT IN (SELECT id FROM valid_chat_ids) "
                    "ORDER BY chat_id"
                ).fetchall()
                orphan_chats = [str(row["chat_id"]) for row in rows]
                context_rows = connection.execute(
                    "SELECT owner_id FROM retrieval_contexts WHERE owner_type='chat' "
                    "AND owner_id NOT IN (SELECT id FROM valid_chat_ids) ORDER BY owner_id"
                ).fetchall()
                orphan_context_chat_ids = [str(row["owner_id"]) for row in context_rows]
            else:
                orphan_context_chat_ids = []

            if not dry_run:
                self._delete_document_records_locked(connection, orphan_documents)
                if valid_chat_ids is not None:
                    for chat_id in orphan_chats:
                        for table in (
                            "chat_knowledge_config", "chat_knowledge_selection",
                            "chat_knowledge_profiles", "retrieval_runs",
                        ):
                            connection.execute(f"DELETE FROM {table} WHERE chat_id=?", (chat_id,))
                    for chat_id in orphan_context_chat_ids:
                        connection.execute(
                            "DELETE FROM retrieval_contexts WHERE owner_type='chat' AND owner_id=?",
                            (chat_id,),
                        )

        return {
            "dry_run": bool(dry_run),
            "orphaned_documents": len(orphan_documents),
            "orphaned_document_ids": orphan_documents,
            "orphaned_chats": len(orphan_chats),
            "orphaned_chat_ids": orphan_chats,
            "orphaned_retrieval_contexts": len(orphan_context_chat_ids),
            "orphaned_retrieval_context_chat_ids": orphan_context_chat_ids,
        }
