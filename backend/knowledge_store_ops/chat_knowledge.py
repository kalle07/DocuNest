"""Chat knowledge operations for KnowledgeStore."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import uuid
from typing import Any
from ..knowledge_common import _now


class ChatKnowledgeOperations:
    """Provide chat knowledge operations to KnowledgeStore."""

    def delete_chat_data(self, chat_id: str) -> dict[str, Any]:
        """Remove all knowledge preferences and retrieval history for one chat."""
        with self._connection() as connection:
            counts = {}
            for table in (
                "chat_knowledge_config", "chat_knowledge_selection",
                "chat_knowledge_profiles", "retrieval_runs",
            ):
                cursor = connection.execute(f"DELETE FROM {table} WHERE chat_id=?", (chat_id,))
                counts[table] = max(0, int(cursor.rowcount))
        return {"chat_id": chat_id, "deleted": counts}

    def settings(self) -> dict[str, str]:
        with self._connection() as connection:
            rows = connection.execute("SELECT key,value FROM model_settings").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_setting(self, key: str, value: Any) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO model_settings(key,value,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
                (key, encoded, _now()),
            )

    @staticmethod
    def _parse_setting(value: str | None, fallback: Any = None) -> Any:
        if value is None:
            return fallback
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    def copy_chat_knowledge(self, source_chat_id: str, target_chat_id: str) -> dict[str, str]:
        """Copy chat retrieval configuration and persisted source history.

        Retrieval records receive new IDs and point at the copied chat, so the
        original and copied conversations never share chat-owned retrieval rows.
        Returns an old-to-new retrieval ID mapping for the copied transcript.
        """
        if not source_chat_id or not target_chat_id or source_chat_id == target_chat_id:
            raise ValueError("Source and target chat IDs must be different and non-empty.")

        retrieval_id_map: dict[str, str] = {}
        with self._connection() as connection:
            config = connection.execute(
                "SELECT library_id,enabled,use_reranker,candidate_count,result_count "
                "FROM chat_knowledge_config WHERE chat_id=?", (source_chat_id,),
            ).fetchone()
            if config:
                connection.execute(
                    "INSERT OR REPLACE INTO chat_knowledge_config "
                    "(chat_id,library_id,enabled,use_reranker,candidate_count,result_count,updated_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (target_chat_id, config["library_id"], config["enabled"],
                     config["use_reranker"], config["candidate_count"],
                     config["result_count"], _now()),
                )

            selections = connection.execute(
                "SELECT item_type,item_id,selected FROM chat_knowledge_selection WHERE chat_id=?",
                (source_chat_id,),
            ).fetchall()
            for item in selections:
                connection.execute(
                    "INSERT OR REPLACE INTO chat_knowledge_selection "
                    "(chat_id,item_type,item_id,selected) VALUES(?,?,?,?)",
                    (target_chat_id, item["item_type"], item["item_id"], item["selected"]),
                )

            profiles = connection.execute(
                "SELECT document_id,embedding_model,chunker_version,selected,updated_at "
                "FROM chat_knowledge_profiles WHERE chat_id=?", (source_chat_id,),
            ).fetchall()
            for profile in profiles:
                connection.execute(
                    "INSERT OR REPLACE INTO chat_knowledge_profiles "
                    "(chat_id,document_id,embedding_model,chunker_version,selected,updated_at) "
                    "VALUES(?,?,?,?,?,?)",
                    (target_chat_id, profile["document_id"], profile["embedding_model"],
                     profile["chunker_version"], profile["selected"], _now()),
                )

            retrievals = connection.execute(
                "SELECT id,library_id,query_text,source_count,used_reranker,created_at "
                "FROM retrieval_runs WHERE chat_id=? ORDER BY created_at,id", (source_chat_id,),
            ).fetchall()
            for retrieval in retrievals:
                old_id = str(retrieval["id"])
                new_id = uuid.uuid4().hex
                retrieval_id_map[old_id] = new_id
                connection.execute(
                    "INSERT INTO retrieval_runs "
                    "(id,chat_id,library_id,query_text,source_count,used_reranker,created_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (new_id, target_chat_id, retrieval["library_id"], retrieval["query_text"],
                     retrieval["source_count"], retrieval["used_reranker"], retrieval["created_at"]),
                )
                sources = connection.execute(
                    "SELECT rank,chunk_id,document_id,index_version,chunk_size,chunk_overlap,chunk_index,"
                    "char_start,char_end,source_path,page_start,page_end,snippet_text,vector_distance,"
                    "rerank_score,embedding_rank,rerank_rank,embedding_query_ranks_json,"
                    "query_rank_details_json FROM retrieval_sources WHERE retrieval_id=? ORDER BY rank",
                    (old_id,),
                ).fetchall()
                connection.executemany(
                    "INSERT INTO retrieval_sources "
                    "(retrieval_id,rank,chunk_id,document_id,index_version,chunk_size,chunk_overlap,chunk_index,"
                    "char_start,char_end,source_path,page_start,page_end,snippet_text,vector_distance,rerank_score,"
                    "embedding_rank,rerank_rank,embedding_query_ranks_json,query_rank_details_json) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(
                        new_id, row["rank"], row["chunk_id"], row["document_id"],
                        row["index_version"], row["chunk_size"], row["chunk_overlap"],
                        row["chunk_index"], row["char_start"], row["char_end"],
                        row["source_path"], row["page_start"], row["page_end"],
                        row["snippet_text"], row["vector_distance"], row["rerank_score"],
                        row["embedding_rank"], row["rerank_rank"], row["embedding_query_ranks_json"],
                        row["query_rank_details_json"],
                    ) for row in sources],
                )

        return retrieval_id_map

    def get_chat_settings(self, chat_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM chat_knowledge_config WHERE chat_id=?", (chat_id,)).fetchone()
            selection = connection.execute(
                "SELECT item_type,item_id,selected FROM chat_knowledge_selection WHERE chat_id=?", (chat_id,)
            ).fetchall()
            profile_selection = connection.execute(
                "SELECT document_id,embedding_model,chunker_version,selected "
                "FROM chat_knowledge_profiles WHERE chat_id=?",
                (chat_id,),
            ).fetchall()
            first_library = connection.execute("SELECT id FROM libraries ORDER BY created_at LIMIT 1").fetchone()
        if row:
            config = dict(row)
            config["enabled"] = bool(config["enabled"])
            config["use_reranker"] = bool(config["use_reranker"])
            config["result_count"] = max(1, min(20, int(config.get("result_count", 6))))
            config["candidate_count"] = max(
                config["result_count"], min(100, max(1, int(config.get("candidate_count", 30))))
            )
            if not config.get("library_id"):
                config["library_id"] = first_library["id"] if first_library else "default"
        else:
            config = {"chat_id": chat_id, "library_id": first_library["id"] if first_library else "default",
                      "enabled": False, "use_reranker": True, "candidate_count": 30, "result_count": 6}
        config["selection"] = [
            {"item_type": item["item_type"], "item_id": item["item_id"], "selected": bool(item["selected"])}
            for item in selection
        ]
        config["profiles"] = [
            {"document_id": item["document_id"], "embedding_model": item["embedding_model"],
             "chunker_version": item["chunker_version"], "selected": bool(item["selected"])}
            for item in profile_selection
        ]
        return config

    def save_chat_settings(self, chat_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        library_id = str(payload.get("library_id") or "default")
        if not any(item["id"] == library_id for item in self.list_libraries()):
            raise KeyError("Library not found.")
        selection = payload.get("selection", [])
        if not isinstance(selection, list):
            raise ValueError("Selection must be a list.")
        result_count = max(1, min(20, int(payload.get("result_count", 6))))
        candidate_count = max(
            result_count, min(100, max(1, int(payload.get("candidate_count", 30))))
        )
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chat_knowledge_config(chat_id,library_id,enabled,use_reranker,candidate_count,result_count,updated_at) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(chat_id) DO UPDATE SET library_id=excluded.library_id,"
                "enabled=excluded.enabled,use_reranker=excluded.use_reranker,candidate_count=excluded.candidate_count,"
                "result_count=excluded.result_count,updated_at=excluded.updated_at",
                (chat_id, library_id, int(bool(payload.get("enabled"))), int(bool(payload.get("use_reranker", True))),
                 candidate_count, result_count, _now()),
            )
            connection.execute("DELETE FROM chat_knowledge_selection WHERE chat_id=?", (chat_id,))
            for item in selection:
                if not isinstance(item, dict) or item.get("item_type") not in {"topic", "document"}:
                    continue
                item_id = str(item.get("item_id") or "")
                if not item_id:
                    continue
                connection.execute(
                    "INSERT OR REPLACE INTO chat_knowledge_selection(chat_id,item_type,item_id,selected) VALUES(?,?,?,?)",
                    (chat_id, item["item_type"], item_id, int(bool(item.get("selected")))),
                )
            connection.execute("DELETE FROM chat_knowledge_profiles WHERE chat_id=?", (chat_id,))
            ignored_foreign_profiles = 0
            ignored_unready_profiles = 0
            for profile in payload.get("profiles", []):
                if not isinstance(profile, dict):
                    continue
                document_id = str(profile.get("document_id") or "")
                embedding_model = str(profile.get("embedding_model") or "")
                chunker_version = str(profile.get("chunker_version") or "")
                if not (document_id and embedding_model and chunker_version):
                    continue
                valid = connection.execute(
                    "SELECT 1 FROM document_index_profiles p JOIN library_documents ld "
                    "ON ld.document_id=p.document_id "
                    "JOIN libraries l ON l.id=ld.library_id "
                    "JOIN documents d ON d.id=p.document_id "
                    "WHERE ld.library_id=? AND p.document_id=? "
                    "AND (l.embedder_id IS NULL OR p.embedding_model=l.embedder_id) "
                    "AND p.embedding_model=? AND p.chunker_version=? AND p.index_status='ready' "
                    "AND p.active_index_version IS NOT NULL AND p.sha256=d.sha256",
                    (library_id, document_id, embedding_model, chunker_version),
                ).fetchone()
                if not valid:
                    expected = connection.execute(
                        "SELECT l.embedder_id,e.model_name FROM libraries l "
                        "LEFT JOIN embedders e ON e.id=l.embedder_id WHERE l.id=?",
                        (library_id,),
                    ).fetchone()
                    expected_id = str(expected["embedder_id"] or "") if expected else ""
                    # Library switches and asynchronous checkbox saves can race:
                    # an older snapshot may still contain profiles from the
                    # previously selected library. Ignore foreign/stale entries
                    # instead of rolling back otherwise valid chat settings.
                    if expected_id and embedding_model != expected_id:
                        ignored_foreign_profiles += 1
                    else:
                        # A profile may be temporarily indexing, stale after an
                        # explicit re-embed, or no longer referenced by the target
                        # library. Keep the chat settings save atomic and successful;
                        # retrieval will only use profiles that are ready at query time.
                        ignored_unready_profiles += 1
                    continue
                connection.execute(
                    "INSERT INTO chat_knowledge_profiles "
                    "(chat_id,document_id,embedding_model,chunker_version,selected,updated_at) "
                    "VALUES(?,?,?,?,?,?)",
                    (chat_id, document_id, embedding_model, chunker_version,
                     int(bool(profile.get("selected", True))), _now()),
                )
        saved = self.get_chat_settings(chat_id)
        saved["ignored_foreign_profiles"] = ignored_foreign_profiles
        saved["ignored_unready_profiles"] = ignored_unready_profiles
        return saved

    def resolve_chat_documents(self, chat_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Resolve selected documents into one retrieval row per selected profile."""
        config = self.get_chat_settings(chat_id)
        library_id = config.get("library_id")
        with self._connection() as connection:
            documents = connection.execute(
                "SELECT d.id,d.source_path,d.text_path,d.active_index_version,d.index_status,"
                "d.sha256,d.active_sha256,d.embedding_model,d.active_embedding_model,"
                "d.active_chunker_version,d.chunk_count "
                "FROM library_documents ld JOIN documents d ON d.id=ld.document_id "
                "WHERE ld.library_id=? AND d.active_index_version IS NOT NULL "
                "AND d.index_status<>'stale' AND d.sha256=d.active_sha256",
                (library_id,),
            ).fetchall()
            profile_rows = connection.execute(
                "SELECT p.document_id,p.embedding_model,p.chunker_version,p.chunk_size,p.chunk_overlap,"
                "p.active_index_version,p.sha256,p.chunk_count,p.embedding_dim "
                "FROM library_documents ld JOIN libraries l ON l.id=ld.library_id "
                "JOIN documents d ON d.id=ld.document_id "
                "JOIN document_index_profiles p ON p.document_id=d.id "
                "WHERE ld.library_id=? AND (l.embedder_id IS NULL OR p.embedding_model=l.embedder_id) "
                "AND p.index_status='ready' AND p.active_index_version IS NOT NULL AND p.sha256=d.sha256",
                (library_id,),
            ).fetchall()
            profile_overrides = connection.execute(
                "SELECT document_id,embedding_model,chunker_version,selected "
                "FROM chat_knowledge_profiles WHERE chat_id=?", (chat_id,),
            ).fetchall()
            links = connection.execute(
                "SELECT td.document_id,td.topic_id FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "WHERE t.library_id=?", (library_id,),
            ).fetchall()
            topic_rows = connection.execute(
                "SELECT id,parent_topic_id FROM topics WHERE library_id=?", (library_id,)
            ).fetchall()

        selected = {(item["item_type"], item["item_id"]): bool(item["selected"])
                    for item in config["selection"]}
        parent_map = {row["id"]: row["parent_topic_id"] for row in topic_rows}
        doc_topics: dict[str, set[str]] = {}
        for link in links:
            doc_topics.setdefault(link["document_id"], set()).add(link["topic_id"])

        profiles_by_document: dict[str, list[dict[str, Any]]] = {}
        for profile in profile_rows:
            profiles_by_document.setdefault(profile["document_id"], []).append(dict(profile))
        overrides_by_document: dict[str, dict[tuple[str, str], bool]] = {}
        for override in profile_overrides:
            overrides_by_document.setdefault(override["document_id"], {})[
                (override["embedding_model"], override["chunker_version"])
            ] = bool(override["selected"])

        effective: list[dict[str, Any]] = []
        for raw_document in documents:
            document = dict(raw_document)
            document_id = document["id"]
            explicit_document = selected.get(("document", document_id))
            if explicit_document is not None:
                include_document = explicit_document
            else:
                topic_states: list[tuple[int, bool]] = []
                for topic_id in doc_topics.get(document_id, set()):
                    current, depth = topic_id, 0
                    while current:
                        state = selected.get(("topic", current))
                        if state is not None:
                            topic_states.append((depth, state))
                        current = parent_map.get(current)
                        depth += 1
                if topic_states:
                    nearest_depth = min(depth for depth, _state in topic_states)
                    include_document = any(
                        state for depth, state in topic_states if depth == nearest_depth
                    )
                else:
                    include_document = False
            available_profiles = profiles_by_document.get(document_id, [])
            explicit_profiles = overrides_by_document.get(document_id)
            if available_profiles:
                # A profile-level check is more specific than topic/document
                # inheritance and can explicitly include a profile even when
                # its parent topic is unchecked.
                if not include_document and not (
                    explicit_profiles and any(explicit_profiles.values())
                ):
                    continue
                for profile in available_profiles:
                    profile_key = (profile["embedding_model"], profile["chunker_version"])
                    if explicit_profiles is not None and not explicit_profiles.get(profile_key, include_document):
                        continue
                    effective.append({
                        **document,
                        "embedding_model": profile["embedding_model"],
                        "chunker_version": profile["chunker_version"],
                        "chunk_size": profile["chunk_size"],
                        "chunk_overlap": profile["chunk_overlap"],
                        "chunk_count": profile["chunk_count"],
                        "active_index_version": profile["active_index_version"],
                    })
            elif include_document and document.get("active_index_version"):
                # Compatibility for metadata databases from builds that have
                # not yet materialized document_index_profiles.
                effective.append(document)
        return config, effective

    def resolve_explicit_documents(
        self, library_id: str, topic_ids: list[str], document_ids: list[str],
        profile_selection: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve API document/topic selection into one row per selected profile.

        With no profile filter, all current ready profiles are returned. When a
        filter is supplied, profiles listed for a document are selected by their
        composite identity; omitted profiles for that document are excluded.
        """
        valid_topics = [str(x) for x in topic_ids if re.fullmatch(r"[0-9a-fA-F]{32}", str(x))]
        valid_docs = [str(x) for x in document_ids if re.fullmatch(r"[0-9a-fA-F]{32}", str(x))]
        requested_by_document: dict[str, dict[tuple[str, str], bool]] = {}
        for item in profile_selection or []:
            if not isinstance(item, dict) or not item.get("document_id"):
                continue
            document_id = str(item.get("document_id"))
            embedding_model = str(item.get("embedding_model") or "")
            chunker_version = str(item.get("chunker_version") or "")
            if not embedding_model or not chunker_version:
                continue
            requested_by_document.setdefault(document_id, {})[(embedding_model, chunker_version)] = bool(
                item.get("selected", True)
            )

        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM libraries WHERE id=?", (library_id,)).fetchone():
                raise ValueError("The requested knowledge library does not exist.")
            included: set[str] = set(valid_docs)
            for topic_id in valid_topics:
                belongs = connection.execute(
                    "SELECT 1 FROM topics WHERE id=? AND library_id=?", (topic_id, library_id)
                ).fetchone()
                if not belongs:
                    raise ValueError(f"Topic {topic_id} does not belong to the requested library.")
                ids = self._topic_descendants(connection, topic_id)
                if not ids:
                    continue
                placeholders = ",".join("?" for _ in ids)
                rows = connection.execute(
                    f"SELECT document_id FROM topic_documents WHERE topic_id IN ({placeholders})", ids
                ).fetchall()
                included.update(row["document_id"] for row in rows)
            if not included:
                return []
            placeholders = ",".join("?" for _ in included)
            documents = connection.execute(
                f"SELECT d.id,d.source_path,d.text_path,d.active_index_version,d.index_status,"
                f"d.sha256,d.active_sha256,d.embedding_model,d.active_embedding_model,"
                f"d.active_chunker_version,d.chunk_count "
                f"FROM library_documents ld JOIN documents d ON d.id=ld.document_id "
                f"WHERE ld.library_id=? AND d.id IN ({placeholders}) "
                "AND d.active_index_version IS NOT NULL AND d.index_status<>'stale' "
                "AND d.sha256=d.active_sha256", (library_id, *included),
            ).fetchall()
            document_ids_found = [row["id"] for row in documents]
            profile_rows: list[sqlite3.Row] = []
            if document_ids_found:
                profile_placeholders = ",".join("?" for _ in document_ids_found)
                profile_rows = connection.execute(
                    f"SELECT p.document_id,p.embedding_model,p.chunker_version,p.chunk_size,p.chunk_overlap,"
                    f"p.active_index_version,p.sha256,p.chunk_count,p.embedding_dim "
                    f"FROM document_index_profiles p JOIN documents d ON d.id=p.document_id "
                    f"JOIN libraries l ON l.id=? "
                    f"WHERE p.document_id IN ({profile_placeholders}) "
                    "AND (l.embedder_id IS NULL OR p.embedding_model=l.embedder_id) "
                    "AND p.index_status='ready' AND p.active_index_version IS NOT NULL AND p.sha256=d.sha256",
                    (library_id, *document_ids_found),
                ).fetchall()

        profiles_by_document: dict[str, list[dict[str, Any]]] = {}
        for profile in profile_rows:
            profiles_by_document.setdefault(profile["document_id"], []).append(dict(profile))

        resolved: list[dict[str, Any]] = []
        for raw_document in documents:
            document = dict(raw_document)
            available_profiles = profiles_by_document.get(document["id"], [])
            requested = requested_by_document.get(document["id"])
            if available_profiles:
                if requested is not None:
                    available_keys = {
                        (profile["embedding_model"], profile["chunker_version"])
                        for profile in available_profiles
                    }
                    invalid_selected = [key for key, selected_value in requested.items()
                                        if selected_value and key not in available_keys]
                    if invalid_selected:
                        raise ValueError(
                            f"A selected embedding profile for document {document['id']} is not ready or is out of date."
                        )
                for profile in available_profiles:
                    key = (profile["embedding_model"], profile["chunker_version"])
                    if requested is not None and not requested.get(key, False):
                        continue
                    resolved.append({
                        **document,
                        "embedding_model": profile["embedding_model"],
                        "chunker_version": profile["chunker_version"],
                        "chunk_size": profile["chunk_size"],
                        "chunk_overlap": profile["chunk_overlap"],
                        "chunk_count": profile["chunk_count"],
                        "active_index_version": profile["active_index_version"],
                    })
            elif document.get("active_index_version"):
                # Backward compatibility for metadata without profile rows.
                resolved.append(document)
        return resolved

    def current_retrieval_document_ids(
        self, library_id: str, documents: list[dict[str, Any]],
    ) -> set[tuple[str, str]]:
        """Return current document/index-version pairs for a library."""
        current: set[tuple[str, str]] = set()
        with self._connection() as connection:
            for document in documents:
                document_id = str(document.get("id") or "")
                index_version = str(document.get("active_index_version") or "")
                if not document_id or not index_version:
                    continue
                row = connection.execute(
                    "SELECT d.sha256,d.active_sha256,d.active_index_version "
                    "FROM library_documents ld JOIN documents d ON d.id=ld.document_id "
                    "WHERE ld.library_id=? AND ld.document_id=?",
                    (library_id, document_id),
                ).fetchone()
                # A profile remains usable while a different profile for the
                # same unchanged TXT is being embedded. The document-level
                # status can temporarily be 'indexing'; validity is determined
                # by the source hash and the individual active profile version.
                if (not row or not row["sha256"] or row["sha256"] != row["active_sha256"]):
                    continue
                if row["active_index_version"] == index_version:
                    current.add((document_id, index_version))
                    continue
                profile = connection.execute(
                    "SELECT 1 FROM document_index_profiles WHERE document_id=? "
                    "AND active_index_version=? AND index_status='ready' AND sha256=?",
                    (document_id, index_version, row["sha256"]),
                ).fetchone()
                if profile:
                    current.add((document_id, index_version))
        return current

    def record_retrieval(self, chat_id: str | None, library_id: str | None, query: str,
                         results: list[dict[str, Any]], use_reranker: bool) -> str:
        retrieval_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO retrieval_runs(id,chat_id,library_id,query_text,source_count,used_reranker,created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (retrieval_id, chat_id, library_id, query, len(results), int(use_reranker), _now()),
            )
            for rank, result in enumerate(results, 1):
                connection.execute(
                    "INSERT INTO retrieval_sources(retrieval_id,rank,chunk_id,document_id,index_version,chunk_size,"
                    "chunk_overlap,chunk_index,char_start,char_end,source_path,page_start,page_end,snippet_text,"
                    "vector_distance,rerank_score,embedding_rank,rerank_rank,embedding_query_ranks_json,"
                    "query_rank_details_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (retrieval_id, rank, result["chunk_id"], result["document_id"],
                     result.get("index_version"), result.get("chunk_size"), result.get("chunk_overlap"),
                     result.get("chunk_index"), result.get("char_start"), result.get("char_end"),
                     Path(str(result["source_path"]).replace("\\", "/")).name,
                     result.get("page_start"), result.get("page_end"), result["text"], result.get("distance"),
                     result.get("rerank_score"), result.get("embedding_rank"), result.get("rerank_rank"),
                     json.dumps(result.get("embedding_query_ranks", []), ensure_ascii=False),
                     json.dumps(result.get("query_rank_details", []), ensure_ascii=False)),
                )
        return retrieval_id

    def get_retrieval(self, retrieval_id: str) -> dict[str, Any] | None:
        """Return persisted retrieval metadata and the exact displayed snippets."""
        with self._connection() as connection:
            run = connection.execute(
                "SELECT * FROM retrieval_runs WHERE id=?", (retrieval_id,)
            ).fetchone()
            if run is None:
                return None
            sources = connection.execute(
                "SELECT rank,chunk_id,document_id,index_version,chunk_size,chunk_overlap,chunk_index,char_start,"
                "char_end,source_path,page_start,page_end,snippet_text,vector_distance,rerank_score,"
                "embedding_rank,rerank_rank,embedding_query_ranks_json,"
                "query_rank_details_json FROM retrieval_sources "
                "WHERE retrieval_id=? ORDER BY rank", (retrieval_id,),
            ).fetchall()
        return {
            **dict(run),
            "sources": [
                {
                    "rank": row["rank"],
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "index_version": row["index_version"],
                    "chunk_size": row["chunk_size"],
                    "chunk_overlap": row["chunk_overlap"],
                    "chunk_index": row["chunk_index"],
                    "char_start": row["char_start"],
                    "char_end": row["char_end"],
                    "source_path": row["source_path"],
                    "source": Path(row["source_path"]).name,
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "text": row["snippet_text"],
                    "distance": row["vector_distance"],
                    "rerank_score": row["rerank_score"],
                    "embedding_rank": row["embedding_rank"],
                    "rerank_rank": row["rerank_rank"],
                    "embedding_query_ranks": json.loads(row["embedding_query_ranks_json"] or "[]"),
                    "query_rank_details": json.loads(row["query_rank_details_json"] or "[]"),
                }
                for row in sources
            ],
        }
