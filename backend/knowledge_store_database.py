"""SQLite connection, transaction and schema lifecycle for the knowledge store.

This module owns only database infrastructure. Domain operations remain on
``KnowledgeStore`` so callers keep the same public interface.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterator

from .knowledge_common import (
    CHUNKER_VERSION,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    SQLITE_PATH,
    _now,
)


class KnowledgeStoreDatabase:
    """Own SQLite path, synchronization, transactions and schema migrations."""

    def __init__(self, path: Path | str = SQLITE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._chat_folder_resolver = None
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        schema = """
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS embedders (
            id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            model_path TEXT NOT NULL,
            file_fingerprint TEXT NOT NULL DEFAULT '',
            file_size INTEGER NOT NULL DEFAULT 0,
            config_sha256 TEXT NOT NULL,
            config_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            metadata_embedding_length INTEGER,
            embedding_dimension INTEGER,
            database_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS libraries (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, embedder_id TEXT REFERENCES embedders(id) ON DELETE RESTRICT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS topics (
            id TEXT PRIMARY KEY, library_id TEXT NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
            parent_topic_id TEXT REFERENCES topics(id) ON DELETE CASCADE,
            name TEXT NOT NULL, is_virtual INTEGER NOT NULL DEFAULT 1,
            sort_order INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_topics_library_parent ON topics(library_id, parent_topic_id);
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, source_path TEXT NOT NULL UNIQUE, source_type TEXT NOT NULL,
            original_pdf_path TEXT, text_path TEXT NOT NULL, sha256 TEXT NOT NULL DEFAULT '',
            source_sha256 TEXT NOT NULL DEFAULT '',
            file_size INTEGER NOT NULL DEFAULT 0, modified_ns INTEGER NOT NULL DEFAULT 0,
            pdf_modified_ns INTEGER NOT NULL DEFAULT 0, parser_version TEXT,
            parse_status TEXT NOT NULL DEFAULT 'not_parsed', parsed_sha256 TEXT NOT NULL DEFAULT '',
            parsed_at TEXT, parser_config_hash TEXT NOT NULL DEFAULT '',
            embedding_model TEXT, embedding_dim INTEGER, active_index_version TEXT,
            active_sha256 TEXT NOT NULL DEFAULT '', active_embedding_model TEXT,
            active_chunker_version TEXT NOT NULL DEFAULT '',
            chunk_count INTEGER NOT NULL DEFAULT 0, index_status TEXT NOT NULL DEFAULT 'pending',
            last_error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS imported_sources (
            path TEXT PRIMARY KEY,
            original_path TEXT,
            sha256 TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK(source_type IN ('pdf','txt')),
            file_size INTEGER NOT NULL DEFAULT 0,
            modified_ns INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_imported_sources_sha256 ON imported_sources(sha256);
        CREATE TABLE IF NOT EXISTS library_documents (
            library_id TEXT NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            added_at TEXT NOT NULL, sort_order INTEGER NOT NULL DEFAULT 0,
            is_root_reference INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(library_id, document_id)
        );
        CREATE TABLE IF NOT EXISTS topic_documents (
            topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            added_at TEXT NOT NULL, sort_order INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(topic_id, document_id)
        );
        CREATE TABLE IF NOT EXISTS document_index_profiles (
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            embedding_model TEXT NOT NULL,
            chunker_version TEXT NOT NULL,
            chunk_size INTEGER NOT NULL,
            chunk_overlap INTEGER NOT NULL,
            active_index_version TEXT,
            sha256 TEXT NOT NULL DEFAULT '',
            chunk_count INTEGER NOT NULL DEFAULT 0,
            embedding_dim INTEGER NOT NULL DEFAULT 0,
            index_status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(document_id, embedding_model, chunker_version)
        );
        CREATE INDEX IF NOT EXISTS idx_document_profiles_ready
            ON document_index_profiles(document_id, index_status, updated_at);
        CREATE TABLE IF NOT EXISTS model_settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS embedder_settings (
            embedder_id TEXT NOT NULL REFERENCES embedders(id) ON DELETE CASCADE,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(embedder_id,key)
        );
        CREATE TABLE IF NOT EXISTS chat_knowledge_config (
            chat_id TEXT PRIMARY KEY, library_id TEXT REFERENCES libraries(id) ON DELETE SET NULL,
            enabled INTEGER NOT NULL DEFAULT 0, use_reranker INTEGER NOT NULL DEFAULT 1,
            candidate_count INTEGER NOT NULL DEFAULT 30, result_count INTEGER NOT NULL DEFAULT 10,
            plagiarism_enabled INTEGER NOT NULL DEFAULT 0,
            plagiarism_max_distance REAL NOT NULL DEFAULT 0.20,
            plagiarism_min_reranker_score REAL NOT NULL DEFAULT 0.0,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_knowledge_selection (
            chat_id TEXT NOT NULL, item_type TEXT NOT NULL CHECK(item_type IN ('topic','document')),
            item_id TEXT NOT NULL, selected INTEGER NOT NULL CHECK(selected IN (0,1)),
            PRIMARY KEY(chat_id, item_type, item_id)
        );
        CREATE TABLE IF NOT EXISTS chat_knowledge_profiles (
            chat_id TEXT NOT NULL,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            embedding_model TEXT NOT NULL,
            chunker_version TEXT NOT NULL,
            selected INTEGER NOT NULL DEFAULT 1 CHECK(selected IN (0,1)),
            updated_at TEXT NOT NULL,
            PRIMARY KEY(chat_id, document_id, embedding_model, chunker_version)
        );
        -- Retrieval settings are owned by either one standalone chat or one
        -- chat-library topic (folder). Chats in the same topic resolve to the
        -- same context and therefore share library and file selections.
        CREATE TABLE IF NOT EXISTS retrieval_contexts (
            id TEXT PRIMARY KEY,
            owner_type TEXT NOT NULL CHECK(owner_type IN ('chat','topic')),
            owner_id TEXT NOT NULL,
            library_id TEXT REFERENCES libraries(id) ON DELETE SET NULL,
            enabled INTEGER NOT NULL DEFAULT 0,
            use_reranker INTEGER NOT NULL DEFAULT 1,
            candidate_count INTEGER NOT NULL DEFAULT 30,
            result_count INTEGER NOT NULL DEFAULT 10,
            plagiarism_enabled INTEGER NOT NULL DEFAULT 0,
            plagiarism_max_distance REAL NOT NULL DEFAULT 0.20,
            plagiarism_min_reranker_score REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(owner_type, owner_id)
        );
        CREATE INDEX IF NOT EXISTS idx_retrieval_context_owner
            ON retrieval_contexts(owner_type, owner_id);
        CREATE TABLE IF NOT EXISTS retrieval_context_selection (
            context_id TEXT NOT NULL REFERENCES retrieval_contexts(id) ON DELETE CASCADE,
            item_type TEXT NOT NULL CHECK(item_type IN ('topic','document')),
            item_id TEXT NOT NULL,
            selected INTEGER NOT NULL CHECK(selected IN (0,1)),
            PRIMARY KEY(context_id, item_type, item_id)
        );
        CREATE TABLE IF NOT EXISTS retrieval_context_profiles (
            context_id TEXT NOT NULL REFERENCES retrieval_contexts(id) ON DELETE CASCADE,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            embedding_model TEXT NOT NULL,
            chunker_version TEXT NOT NULL,
            selected INTEGER NOT NULL DEFAULT 1 CHECK(selected IN (0,1)),
            updated_at TEXT NOT NULL,
            PRIMARY KEY(context_id, document_id, embedding_model, chunker_version)
        );
        CREATE TABLE IF NOT EXISTS index_jobs (
            id TEXT PRIMARY KEY, status TEXT NOT NULL, total_items INTEGER NOT NULL DEFAULT 0,
            completed_items INTEGER NOT NULL DEFAULT 0, current_item TEXT, message TEXT,
            phase TEXT NOT NULL DEFAULT '', phase_completed INTEGER NOT NULL DEFAULT 0,
            phase_total INTEGER NOT NULL DEFAULT 0, rate_per_second REAL NOT NULL DEFAULT 0,
            elapsed_seconds REAL NOT NULL DEFAULT 0, details_json TEXT NOT NULL DEFAULT '{}',
            errors_json TEXT NOT NULL DEFAULT '[]', results_json TEXT NOT NULL DEFAULT '[]',
            started_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS retrieval_runs (
            id TEXT PRIMARY KEY, chat_id TEXT, library_id TEXT, query_text TEXT NOT NULL,
            source_count INTEGER NOT NULL DEFAULT 0, used_reranker INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS retrieval_sources (
            retrieval_id TEXT NOT NULL REFERENCES retrieval_runs(id) ON DELETE CASCADE,
            rank INTEGER NOT NULL, chunk_id TEXT NOT NULL, document_id TEXT NOT NULL,
            index_version TEXT, chunk_size INTEGER, chunk_overlap INTEGER, chunk_index INTEGER,
            char_start INTEGER, char_end INTEGER,
            source_path TEXT NOT NULL, page_start INTEGER, page_end INTEGER,
            snippet_text TEXT NOT NULL, vector_distance REAL, rerank_score REAL,
            embedding_rank INTEGER, rerank_rank INTEGER,
            embedding_query_ranks_json TEXT NOT NULL DEFAULT '[]',
            query_rank_details_json TEXT NOT NULL DEFAULT '[]',
            context_group_rank INTEGER,
            context_group_score REAL,
            context_group_size INTEGER,
            merged_with_json TEXT NOT NULL DEFAULT '[]',
            PRIMARY KEY(retrieval_id, rank)
        );
        """
        with self._lock, self._connection() as connection:
            connection.executescript(schema)
            embedder_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(embedders)").fetchall()
            }
            # Full-file model hashes are no longer part of embedder identity.
            # Remove the obsolete column from existing registries; model IDs,
            # library links and vector databases remain unchanged. Legacy rows
            # acquire a prefix fingerprint when the model is next inspected.
            for obsolete_column in ("file_sha256", "legacy_file_sha256"):
                if obsolete_column in embedder_columns:
                    connection.execute(
                        f"ALTER TABLE embedders DROP COLUMN {obsolete_column}"
                    )
                    embedder_columns.remove(obsolete_column)
            if "file_fingerprint" not in embedder_columns:
                connection.execute(
                    "ALTER TABLE embedders ADD COLUMN file_fingerprint TEXT NOT NULL DEFAULT ''"
                )
            if "file_size" not in embedder_columns:
                connection.execute(
                    "ALTER TABLE embedders ADD COLUMN file_size INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_embedders_fingerprint_config "
                "ON embedders(file_fingerprint,file_size,config_sha256)"
            )
            self._migrate_legacy_chunk_defaults(connection)
            # Plagiarism comparison is a per-chat/topic retrieval-context option.
            # Keep additive compatibility columns in both authoritative context
            # settings and the legacy per-chat mirror used by older operations.
            for table_name in ("chat_knowledge_config", "retrieval_contexts"):
                columns = {
                    row["name"] for row in connection.execute(
                        f"PRAGMA table_info({table_name})"
                    ).fetchall()
                }
                for column_name, definition in (
                    ("plagiarism_enabled", "INTEGER NOT NULL DEFAULT 0"),
                    ("plagiarism_max_distance", "REAL NOT NULL DEFAULT 0.20"),
                    ("plagiarism_min_reranker_score", "REAL NOT NULL DEFAULT 0.0"),
                ):
                    if column_name not in columns:
                        connection.execute(
                            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}"
                        )
            library_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(libraries)").fetchall()
            }
            if "embedder_id" not in library_columns:
                connection.execute(
                    "ALTER TABLE libraries ADD COLUMN embedder_id TEXT REFERENCES embedders(id) ON DELETE RESTRICT"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_libraries_embedder ON libraries(embedder_id, name)"
            )
            retrieval_source_columns = {
                row["name"] for row in connection.execute(
                    "PRAGMA table_info(retrieval_sources)"
                ).fetchall()
            }
            for column_name, definition in (
                ("index_version", "TEXT"),
                ("chunk_size", "INTEGER"),
                ("chunk_overlap", "INTEGER"),
                ("chunk_index", "INTEGER"),
                ("char_start", "INTEGER"),
                ("char_end", "INTEGER"),
                ("embedding_rank", "INTEGER"),
                ("rerank_rank", "INTEGER"),
                ("embedding_query_ranks_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("query_rank_details_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("context_group_rank", "INTEGER"),
                ("context_group_score", "REAL"),
                ("context_group_size", "INTEGER"),
                ("merged_with_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if column_name not in retrieval_source_columns:
                    connection.execute(
                        f"ALTER TABLE retrieval_sources ADD COLUMN {column_name} {definition}"
                    )
            # Preserve file order when moving/copying references within a topic.
            # These additive migrations retain all existing placements.
            for table in ("library_documents", "topic_documents"):
                columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
                if "sort_order" not in columns:
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0")
                if table == "library_documents" and "is_root_reference" not in columns:
                    connection.execute(
                        "ALTER TABLE library_documents ADD COLUMN is_root_reference INTEGER NOT NULL DEFAULT 0"
                    )
                    # Legacy documents with no topic placement are root-level items.
                    connection.execute(
                        "UPDATE library_documents SET is_root_reference=1 WHERE NOT EXISTS ("
                        "SELECT 1 FROM topic_documents td WHERE td.document_id=library_documents.document_id "
                        "AND td.topic_id IN (SELECT id FROM topics WHERE library_id=library_documents.library_id))"
                    )
            # Safe additive migration for a knowledge database created by an
            # earlier integration build. Never drop or overwrite existing rows.
            profile_columns = {
                row["name"]: row for row in connection.execute(
                    "PRAGMA table_info(chat_knowledge_profiles)"
                ).fetchall()
            }
            profile_primary_key = [
                name for _position, name in sorted(
                    (int(row["pk"]), name) for name, row in profile_columns.items() if int(row["pk"])
                )
            ]
            expected_profile_key = [
                "chat_id", "document_id", "embedding_model", "chunker_version"
            ]
            if "selected" not in profile_columns or profile_primary_key != expected_profile_key:
                # Earlier versions allowed only one selected profile per file.
                # Rebuild the table with a composite profile identity and retain
                # every old selection as selected=True.
                connection.execute(
                    "ALTER TABLE chat_knowledge_profiles RENAME TO chat_knowledge_profiles_legacy"
                )
                connection.execute(
                    "CREATE TABLE chat_knowledge_profiles ("
                    "chat_id TEXT NOT NULL,"
                    "document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,"
                    "embedding_model TEXT NOT NULL,"
                    "chunker_version TEXT NOT NULL,"
                    "selected INTEGER NOT NULL DEFAULT 1 CHECK(selected IN (0,1)),"
                    "updated_at TEXT NOT NULL,"
                    "PRIMARY KEY(chat_id,document_id,embedding_model,chunker_version))"
                )
                legacy_columns = {
                    row["name"] for row in connection.execute(
                        "PRAGMA table_info(chat_knowledge_profiles_legacy)"
                    ).fetchall()
                }
                if {"chat_id", "document_id", "embedding_model", "chunker_version", "updated_at"}.issubset(legacy_columns):
                    connection.execute(
                        "INSERT OR IGNORE INTO chat_knowledge_profiles "
                        "(chat_id,document_id,embedding_model,chunker_version,selected,updated_at) "
                        "SELECT chat_id,document_id,embedding_model,chunker_version,1,updated_at "
                        "FROM chat_knowledge_profiles_legacy"
                    )
                connection.execute("DROP TABLE chat_knowledge_profiles_legacy")

            document_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "source_sha256" not in document_columns:
                connection.execute("ALTER TABLE documents ADD COLUMN source_sha256 TEXT NOT NULL DEFAULT ''")
            if "active_sha256" not in document_columns:
                connection.execute("ALTER TABLE documents ADD COLUMN active_sha256 TEXT NOT NULL DEFAULT ''")
                connection.execute(
                    "UPDATE documents SET active_sha256=sha256 "
                    "WHERE active_index_version IS NOT NULL AND active_sha256=''"
                )
            if "active_embedding_model" not in document_columns:
                connection.execute("ALTER TABLE documents ADD COLUMN active_embedding_model TEXT")
                connection.execute(
                    "UPDATE documents SET active_embedding_model=embedding_model "
                    "WHERE active_index_version IS NOT NULL AND active_embedding_model IS NULL"
                )
            if "active_chunker_version" not in document_columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN active_chunker_version TEXT NOT NULL DEFAULT ''"
                )
            for column, definition in {
                "parse_status": "TEXT NOT NULL DEFAULT 'not_parsed'",
                "parsed_sha256": "TEXT NOT NULL DEFAULT ''",
                "parsed_at": "TEXT",
                "parser_config_hash": "TEXT NOT NULL DEFAULT ''",
            }.items():
                if column not in document_columns:
                    connection.execute(f"ALTER TABLE documents ADD COLUMN {column} {definition}")
            # Preserve the single active index created by earlier builds as the
            # first profile, so existing embeddings remain discoverable.
            connection.execute(
                "INSERT OR IGNORE INTO document_index_profiles "
                "(document_id,embedding_model,chunker_version,chunk_size,chunk_overlap,active_index_version,"
                "sha256,chunk_count,embedding_dim,index_status,created_at,updated_at) "
                "SELECT id,COALESCE(active_embedding_model,embedding_model,'unknown'),"
                "COALESCE(NULLIF(active_chunker_version,''),?),?,?,active_index_version,"
                "COALESCE(NULLIF(active_sha256,''),sha256),chunk_count,COALESCE(embedding_dim,0),"
                "CASE WHEN active_index_version IS NULL THEN 'pending' ELSE 'ready' END,created_at,updated_at "
                "FROM documents WHERE active_index_version IS NOT NULL",
                (CHUNKER_VERSION, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP),
            )
            # Repair older library trees where topic_documents existed without
            # the matching library_documents membership row.
            connection.execute(
                "INSERT OR IGNORE INTO library_documents(library_id,document_id,added_at) "
                "SELECT DISTINCT t.library_id,td.document_id,? FROM topic_documents td "
                "JOIN topics t ON t.id=td.topic_id", (_now(),)
            )
            # Older builds saved absolute source paths with retrieved snippets.
            # Keep only basenames in retrieval history; canonical paths remain
            # private in the documents table for incremental change detection.
            old_sources = connection.execute(
                "SELECT retrieval_id,rank,source_path FROM retrieval_sources"
            ).fetchall()
            for source_row in old_sources:
                filename = Path(source_row["source_path"].replace("\\", "/")).name
                if filename != source_row["source_path"]:
                    connection.execute(
                        "UPDATE retrieval_sources SET source_path=? WHERE retrieval_id=? AND rank=?",
                        (filename, source_row["retrieval_id"], source_row["rank"]),
                    )
            job_columns = {row["name"] for row in connection.execute("PRAGMA table_info(index_jobs)").fetchall()}
            job_migrations = {
                "phase": "TEXT NOT NULL DEFAULT ''",
                "phase_completed": "INTEGER NOT NULL DEFAULT 0",
                "phase_total": "INTEGER NOT NULL DEFAULT 0",
                "rate_per_second": "REAL NOT NULL DEFAULT 0",
                "elapsed_seconds": "REAL NOT NULL DEFAULT 0",
                "details_json": "TEXT NOT NULL DEFAULT '{}'",
                "results_json": "TEXT NOT NULL DEFAULT '[]'",
            }
            for column, definition in job_migrations.items():
                if column not in job_columns:
                    connection.execute(f"ALTER TABLE index_jobs ADD COLUMN {column} {definition}")
            row = connection.execute("SELECT id FROM libraries ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                now = _now()
                connection.execute(
                    "INSERT INTO libraries(id,name,created_at,updated_at) VALUES(?,?,?,?)",
                    ("default", "Default Library", now, now),
                )
            # Imported-source hashes are duplicate-detection metadata, not
            # permanent ownership records. Remove stale identities left by an
            # earlier clear/delete operation. Keep rows for source or parsed
            # text files that are still attached to at least one library.
            connection.execute(
                "DELETE FROM imported_sources WHERE NOT EXISTS ("
                "SELECT 1 FROM documents d JOIN library_documents ld ON ld.document_id=d.id "
                "WHERE imported_sources.path=d.source_path OR imported_sources.path=d.text_path)"
            )
            # One-time-in-effect cleanup on every open: source identity rows are
            # duplicate-index metadata, not permanent file ownership. Retain
            # identities only while a document remains attached to a library.
            # Original imported PDF/TXT bytes are deliberately left on disk.
            connection.execute(
                "DELETE FROM imported_sources WHERE NOT EXISTS ("
                "SELECT 1 FROM documents d JOIN library_documents ld ON ld.document_id=d.id "
                "WHERE imported_sources.path=d.source_path OR imported_sources.path=d.text_path)"
            )


    @staticmethod
    def _migrate_legacy_chunk_defaults(connection: sqlite3.Connection) -> None:
        """Move the previously implicit 1,500/150 defaults to 2,000/200.

        Only migrate when both saved values still equal the previous defaults.
        Any non-default pair is treated as an intentional user configuration.
        """
        rows = connection.execute(
            "SELECT key,value FROM model_settings WHERE key IN ('chunk_size','chunk_overlap')"
        ).fetchall()
        values: dict[str, int] = {}
        for row in rows:
            try:
                values[row['key']] = int(json.loads(row['value']))
            except (TypeError, ValueError, json.JSONDecodeError):
                return
        if values != {'chunk_size': 1500, 'chunk_overlap': 150}:
            return

        now = _now()
        connection.execute(
            "UPDATE model_settings SET value=?,updated_at=? WHERE key='chunk_size'",
            (json.dumps(DEFAULT_CHUNK_SIZE), now),
        )
        connection.execute(
            "UPDATE model_settings SET value=?,updated_at=? WHERE key='chunk_overlap'",
            (json.dumps(DEFAULT_OVERLAP), now),
        )
