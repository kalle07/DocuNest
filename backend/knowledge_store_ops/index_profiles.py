"""Index profiles operations for KnowledgeStore."""

from __future__ import annotations

from typing import Any
from ..knowledge_common import _now


class IndexProfileOperations:
    """Provide index profiles operations to KnowledgeStore."""

    def get_index_profile(self, document_id: str, embedding_model: str,
                          chunker_version: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM document_index_profiles WHERE document_id=? AND embedding_model=? AND chunker_version=?",
                (document_id, embedding_model, chunker_version),
            ).fetchone()
        return self._dict(row)

    def begin_index_profile(self, document_id: str, embedding_model: str, chunker_version: str,
                            chunk_size: int, chunk_overlap: int, file_hash: str) -> None:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO document_index_profiles(document_id,embedding_model,chunker_version,chunk_size,"
                "chunk_overlap,sha256,index_status,created_at,updated_at) VALUES(?,?,?,?,?,?,'indexing',?,?) "
                "ON CONFLICT(document_id,embedding_model,chunker_version) DO UPDATE SET "
                "chunk_size=excluded.chunk_size,chunk_overlap=excluded.chunk_overlap,sha256=excluded.sha256,"
                "index_status='indexing',updated_at=excluded.updated_at",
                (document_id, embedding_model, chunker_version, chunk_size, chunk_overlap, file_hash, now, now),
            )

    def mark_index_profile_ready(self, document_id: str, embedding_model: str, chunker_version: str,
                                 index_version: str, file_hash: str, chunk_count: int, embedding_dim: int) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE document_index_profiles SET active_index_version=?,sha256=?,chunk_count=?,embedding_dim=?,"
                "index_status='ready',updated_at=? WHERE document_id=? AND embedding_model=? AND chunker_version=?",
                (index_version, file_hash, chunk_count, embedding_dim, _now(),
                 document_id, embedding_model, chunker_version),
            )

    def commit_index_activation(
        self, *, library_id: str, document_id: str, topic_id: str | None,
        embedding_model: str, chunker_version: str, index_version: str,
        file_hash: str, chunk_count: int, embedding_dim: int, add_reference: bool = True,
    ) -> None:
        """Atomically activate an index profile and its library placement.

        LanceDB rows are written to a temporary version before this method is
        called. This single SQLite transaction publishes both the ready
        profile/document metadata and the library/topic relationship.
        """
        with self._connection() as connection:
            if add_reference:
                self._add_document_reference_with_connection(
                    connection, library_id, document_id, topic_id
                )
            profile_result = connection.execute(
                "UPDATE document_index_profiles SET active_index_version=?,sha256=?,chunk_count=?,embedding_dim=?,"
                "index_status='ready',updated_at=? WHERE document_id=? AND embedding_model=? AND chunker_version=?",
                (index_version, file_hash, chunk_count, embedding_dim, _now(),
                 document_id, embedding_model, chunker_version),
            )
            if profile_result.rowcount != 1:
                raise KeyError("Index profile is no longer available for activation.")
            document_result = connection.execute(
                "UPDATE documents SET active_index_version=?,chunk_count=?,embedding_dim=?,sha256=?,embedding_model=?,"
                "active_sha256=?,active_embedding_model=?,active_chunker_version=?,"
                "index_status='ready',last_error=NULL,updated_at=? WHERE id=?",
                (index_version, chunk_count, embedding_dim, file_hash, embedding_model,
                 file_hash, embedding_model, chunker_version, _now(), document_id),
            )
            if document_result.rowcount != 1:
                raise KeyError("Document metadata is no longer available for activation.")

    def restore_index_profile(self, document_id: str, embedding_model: str, chunker_version: str,
                              previous: dict[str, Any] | None) -> None:
        with self._connection() as connection:
            if previous and previous.get("active_index_version"):
                connection.execute(
                    "UPDATE document_index_profiles SET active_index_version=?,sha256=?,chunk_count=?,embedding_dim=?,"
                    "index_status='ready',updated_at=? WHERE document_id=? AND embedding_model=? AND chunker_version=?",
                    (previous.get("active_index_version"), previous.get("sha256", ""),
                     previous.get("chunk_count", 0), previous.get("embedding_dim", 0), _now(),
                     document_id, embedding_model, chunker_version),
                )
            elif previous:
                # A full embedder refresh deliberately clears active vector IDs
                # before rebuilding. If one profile then fails, retain its saved
                # per-file chunk settings so the user can safely rerun Refresh.
                connection.execute(
                    "UPDATE document_index_profiles SET active_index_version=NULL,sha256=?,chunk_count=0,"
                    "embedding_dim=0,index_status='stale',updated_at=? "
                    "WHERE document_id=? AND embedding_model=? AND chunker_version=?",
                    (str(previous.get("sha256") or ""), _now(),
                     document_id, embedding_model, chunker_version),
                )
            else:
                connection.execute(
                    "DELETE FROM document_index_profiles WHERE document_id=? AND embedding_model=? AND chunker_version=?",
                    (document_id, embedding_model, chunker_version),
                )

    def invalidate_embedder_index_profiles(self, embedding_model: str) -> dict[str, int]:
        """Mark every vector profile for an embedder unavailable after its table is dropped.

        Chunk settings remain stored so a cancelled or failed full refresh can
        be safely rerun using the same per-document configuration.
        """
        identity = str(embedding_model or "").strip()
        if not identity:
            raise ValueError("An embedder identity is required to invalidate its index profiles.")
        now = _now()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT document_id FROM document_index_profiles WHERE embedding_model=?",
                (identity,),
            ).fetchall()
            document_ids = [str(row["document_id"]) for row in rows]
            profile_result = connection.execute(
                "UPDATE document_index_profiles SET active_index_version=NULL,index_status='stale',"
                "chunk_count=0,embedding_dim=0,updated_at=? WHERE embedding_model=?",
                (now, identity),
            )
            document_result = connection.execute(
                "UPDATE documents SET active_index_version=NULL,active_sha256='',"
                "active_embedding_model=NULL,active_chunker_version='',chunk_count=0,embedding_dim=NULL,"
                "index_status='pending',last_error=NULL,updated_at=? "
                "WHERE active_embedding_model=?",
                (now, identity),
            )
        return {
            "documents": len(document_ids),
            "profiles": int(profile_result.rowcount or 0),
            "active_documents_reset": int(document_result.rowcount or 0),
        }

    def list_index_profiles(self, document_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT p.embedding_model,p.chunker_version,p.chunk_size,p.chunk_overlap,p.active_index_version,"
                "p.sha256,p.chunk_count,p.embedding_dim,p.index_status,p.created_at,p.updated_at "
                "FROM document_index_profiles p JOIN documents d ON d.id=p.document_id "
                "WHERE p.document_id=? AND p.active_index_version IS NOT NULL "
                "AND p.index_status='ready' AND p.sha256=d.sha256 "
                "ORDER BY p.updated_at DESC", (document_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_stale_index_profiles(self, embedding_model: str) -> int:
        """Delete superseded profile metadata after a complete embedder refresh."""
        identity = str(embedding_model or "").strip()
        if not identity:
            raise ValueError("An embedder identity is required to remove stale profiles.")
        with self._connection() as connection:
            result = connection.execute(
                "DELETE FROM document_index_profiles WHERE embedding_model=? AND index_status<>'ready'",
                (identity,),
            )
        return max(0, int(result.rowcount or 0))
