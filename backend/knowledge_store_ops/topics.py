"""Topics operations for KnowledgeStore."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import uuid
from typing import Any
from ..knowledge_common import _now
from ..knowledge_common import _stable_document_id


class TopicOperations:
    """Provide topics operations to KnowledgeStore."""

    def create_topic(self, library_id: str, name: str, parent_topic_id: str | None = None) -> dict[str, Any]:
        name = " ".join(name.split()).strip()
        if not name:
            raise ValueError("Topic name cannot be empty.")
        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM libraries WHERE id=?", (library_id,)).fetchone():
                raise KeyError("Library not found.")
            if parent_topic_id and not connection.execute(
                "SELECT 1 FROM topics WHERE id=? AND library_id=?", (parent_topic_id, library_id)
            ).fetchone():
                raise KeyError("Parent topic not found in this library.")
            topic_id, now = uuid.uuid4().hex, _now()
            if parent_topic_id is None:
                next_order = connection.execute(
                    "SELECT COALESCE(MAX(sort_order),0)+10 FROM topics WHERE library_id=? AND parent_topic_id IS NULL",
                    (library_id,),
                ).fetchone()[0]
            else:
                next_order = connection.execute(
                    "SELECT COALESCE(MAX(sort_order),0)+10 FROM topics WHERE library_id=? AND parent_topic_id=?",
                    (library_id, parent_topic_id),
                ).fetchone()[0]
            connection.execute(
                "INSERT INTO topics(id,library_id,parent_topic_id,name,is_virtual,sort_order,created_at,updated_at) "
                "VALUES(?,?,?,?,1,?,?,?)", (topic_id, library_id, parent_topic_id, name, next_order, now, now)
            )
        return {"id": topic_id, "library_id": library_id, "parent_topic_id": parent_topic_id,
                "name": name, "is_virtual": True, "children": [], "documents": []}

    def get_or_create_topic(self, library_id: str, name: str, parent_topic_id: str | None) -> dict[str, Any]:
        """Return an existing sibling topic or create it for an imported folder."""
        name = " ".join(name.split()).strip()
        if not name:
            raise ValueError("Topic name cannot be empty.")
        with self._connection() as connection:
            if not connection.execute("SELECT 1 FROM libraries WHERE id=?", (library_id,)).fetchone():
                raise KeyError("Library not found.")
            if parent_topic_id and not connection.execute(
                "SELECT 1 FROM topics WHERE id=? AND library_id=?", (parent_topic_id, library_id)
            ).fetchone():
                raise KeyError("Parent topic not found in this library.")
            if parent_topic_id is None:
                row = connection.execute(
                    "SELECT * FROM topics WHERE library_id=? AND parent_topic_id IS NULL AND name=? COLLATE NOCASE LIMIT 1",
                    (library_id, name),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM topics WHERE library_id=? AND parent_topic_id=? AND name=? COLLATE NOCASE LIMIT 1",
                    (library_id, parent_topic_id, name),
                ).fetchone()
            if row is None:
                topic_id, now = uuid.uuid4().hex, _now()
                if parent_topic_id is None:
                    next_order = connection.execute(
                        "SELECT COALESCE(MAX(sort_order),0)+10 FROM topics WHERE library_id=? AND parent_topic_id IS NULL",
                        (library_id,),
                    ).fetchone()[0]
                else:
                    next_order = connection.execute(
                        "SELECT COALESCE(MAX(sort_order),0)+10 FROM topics WHERE library_id=? AND parent_topic_id=?",
                        (library_id, parent_topic_id),
                    ).fetchone()[0]
                connection.execute(
                    "INSERT INTO topics(id,library_id,parent_topic_id,name,is_virtual,sort_order,created_at,updated_at) "
                    "VALUES(?,?,?,?,1,?,?,?)", (topic_id, library_id, parent_topic_id, name, next_order, now, now)
                )
                return {"id": topic_id, "library_id": library_id, "parent_topic_id": parent_topic_id,
                        "name": name, "is_virtual": True}
            return dict(row)

    def rename_topic(self, topic_id: str, name: str) -> dict[str, Any]:
        name = " ".join(name.split()).strip()
        if not name:
            raise ValueError("Topic name cannot be empty.")
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE topics SET name=?,updated_at=? WHERE id=?", (name, _now(), topic_id)
            )
            if cursor.rowcount == 0:
                raise KeyError("Topic not found.")
            row = connection.execute("SELECT * FROM topics WHERE id=?", (topic_id,)).fetchone()
        return dict(row)

    def _topic_descendants(self, connection: sqlite3.Connection, topic_id: str) -> list[str]:
        rows = connection.execute(
            "WITH RECURSIVE tree(id) AS (SELECT id FROM topics WHERE id=? "
            "UNION ALL SELECT t.id FROM topics t JOIN tree p ON t.parent_topic_id=p.id) "
            "SELECT id FROM tree", (topic_id,)
        ).fetchall()
        return [row["id"] for row in rows]

    def delete_topic(self, topic_id: str) -> dict[str, Any]:
        """Delete one topic subtree and collect documents it orphaned."""
        return self.delete_topics([topic_id])

    def delete_topics(
        self, topic_ids: list[str], library_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete several topic subtrees in one transaction.

        Descendants are included automatically. Overlapping selections (for
        example, selecting both a parent and its child) are deduplicated.
        """
        requested_ids = list(dict.fromkeys(str(item).strip() for item in topic_ids if str(item).strip()))
        if not requested_ids:
            raise ValueError("Select at least one topic to delete.")

        with self._connection() as connection:
            placeholders = ",".join("?" for _ in requested_ids)
            rows = connection.execute(
                f"SELECT id, library_id FROM topics WHERE id IN ({placeholders})",
                requested_ids,
            ).fetchall()
            found_ids = {str(row["id"]) for row in rows}
            missing_ids = [item for item in requested_ids if item not in found_ids]
            if missing_ids:
                raise KeyError("One or more selected topics no longer exist.")
            library_ids = {str(row["library_id"]) for row in rows}
            if len(library_ids) != 1:
                raise ValueError("Topics from different libraries cannot be deleted together.")
            target_library_id = next(iter(library_ids))
            if library_id is not None and target_library_id != library_id:
                raise ValueError("Selected topics do not belong to the selected library.")

            ids_set: set[str] = set()
            for topic_id in requested_ids:
                ids_set.update(self._topic_descendants(connection, topic_id))
            ids = sorted(ids_set)
            topic_placeholders = ",".join("?" for _ in ids)
            document_ids = [row["document_id"] for row in connection.execute(
                f"SELECT DISTINCT document_id FROM topic_documents WHERE topic_id IN ({topic_placeholders})",
                ids,
            ).fetchall()]
            connection.execute(
                f"DELETE FROM chat_knowledge_selection WHERE item_type='topic' AND item_id IN ({topic_placeholders})",
                ids,
            )
            connection.execute(
                f"DELETE FROM retrieval_context_selection WHERE item_type='topic' "
                f"AND item_id IN ({topic_placeholders})", ids,
            )
            connection.execute(f"DELETE FROM topics WHERE id IN ({topic_placeholders})", ids)

            # A topic-only library placement is not a root-level placement.
            # Remove that library reference only when no sibling/other topic
            # still places the document and the root flag is not set.
            for document_id in document_ids:
                remaining_topic = connection.execute(
                    "SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                    "WHERE t.library_id=? AND td.document_id=? LIMIT 1",
                    (target_library_id, document_id),
                ).fetchone()
                root = connection.execute(
                    "SELECT is_root_reference FROM library_documents WHERE library_id=? AND document_id=?",
                    (target_library_id, document_id),
                ).fetchone()
                if not remaining_topic and root and not root["is_root_reference"]:
                    connection.execute(
                        "DELETE FROM library_documents WHERE library_id=? AND document_id=?",
                        (target_library_id, document_id),
                    )

            orphan_ids = self._orphan_document_ids_locked(connection)
            deleted_documents = self._delete_document_records_locked(connection, orphan_ids)

        return {
            "deleted_topics": len(ids),
            "deleted_topic_ids": ids,
            "deleted_documents": deleted_documents,
            "orphaned_document_ids": orphan_ids,
            "library_id": target_library_id,
        }

    def transfer_topic(
        self,
        topic_id: str,
        target_parent_id: str | None,
        copy_item: bool,
        insert_before_topic_id: str | None = None,
    ) -> dict[str, Any]:
        """Move/copy a topic subtree to a parent and position in the hierarchy."""
        with self._connection() as connection:
            source = connection.execute("SELECT * FROM topics WHERE id=?", (topic_id,)).fetchone()
            if source is None:
                raise KeyError("Topic not found.")
            library_id = source["library_id"]
            if target_parent_id and not connection.execute(
                "SELECT 1 FROM topics WHERE id=? AND library_id=?", (target_parent_id, library_id)
            ).fetchone():
                raise KeyError("Target topic not found in this library.")
            descendants = self._topic_descendants(connection, topic_id)
            if target_parent_id in descendants:
                raise ValueError("A topic cannot be moved inside itself or one of its descendants.")

            if insert_before_topic_id:
                anchor = connection.execute(
                    "SELECT id,parent_topic_id FROM topics WHERE id=? AND library_id=?",
                    (insert_before_topic_id, library_id),
                ).fetchone()
                if anchor is None or anchor["parent_topic_id"] != target_parent_id:
                    raise ValueError("The target topic is not a sibling in the destination hierarchy.")
                if insert_before_topic_id in descendants and not (copy_item and insert_before_topic_id == topic_id):
                    raise ValueError("A topic cannot be positioned relative to itself or its descendants.")

            def reorder_siblings(parent_id: str | None, ordered_ids: list[str]) -> None:
                for order, sibling_id in enumerate(ordered_ids, start=1):
                    connection.execute(
                        "UPDATE topics SET sort_order=?,updated_at=? WHERE id=? AND library_id=?",
                        (order * 10, _now(), sibling_id, library_id),
                    )

            # Snapshot destination siblings before creating/moving the root node.
            if target_parent_id is None:
                siblings = connection.execute(
                    "SELECT id FROM topics WHERE library_id=? AND parent_topic_id IS NULL ORDER BY sort_order,name COLLATE NOCASE",
                    (library_id,),
                ).fetchall()
            else:
                siblings = connection.execute(
                    "SELECT id FROM topics WHERE library_id=? AND parent_topic_id=? ORDER BY sort_order,name COLLATE NOCASE",
                    (library_id, target_parent_id),
                ).fetchall()
            sibling_ids = [row["id"] for row in siblings if copy_item or row["id"] != topic_id]
            insert_at = sibling_ids.index(insert_before_topic_id) if insert_before_topic_id in sibling_ids else len(sibling_ids)

            if copy_item:
                mapping: dict[str, str] = {}
                descendant_rows = {
                    row["id"]: row for row in connection.execute(
                        "SELECT * FROM topics WHERE id IN (" + ",".join("?" for _ in descendants) + ")",
                        descendants,
                    ).fetchall()
                }
                depth_by_id: dict[str, int] = {topic_id: 0}

                def topic_depth(old_id: str) -> int:
                    if old_id in depth_by_id:
                        return depth_by_id[old_id]
                    parent_id = descendant_rows[old_id]["parent_topic_id"]
                    depth = topic_depth(parent_id) + 1 if parent_id in descendant_rows else 0
                    depth_by_id[old_id] = depth
                    return depth

                for old_id in descendants:
                    topic_depth(old_id)
                ordered_descendants = sorted(descendants, key=lambda value: (depth_by_id[value], value))
                for old_id in ordered_descendants:
                    row = descendant_rows[old_id]
                    new_id = uuid.uuid4().hex
                    mapping[old_id] = new_id
                    parent = mapping.get(row["parent_topic_id"], target_parent_id if old_id == topic_id else None)
                    connection.execute(
                        "INSERT INTO topics(id,library_id,parent_topic_id,name,is_virtual,sort_order,created_at,updated_at) "
                        "VALUES(?,?,?,?,1,?,?,?)",
                        (new_id, row["library_id"], parent,
                         row["name"] + " (copy)" if old_id == topic_id else row["name"],
                         row["sort_order"], _now(), _now()),
                    )
                    docs = connection.execute(
                        "SELECT document_id,sort_order FROM topic_documents WHERE topic_id=? ORDER BY sort_order,document_id",
                        (old_id,),
                    ).fetchall()
                    for doc in docs:
                        connection.execute(
                            "INSERT OR IGNORE INTO topic_documents(topic_id,document_id,added_at,sort_order) "
                            "VALUES(?,?,?,?)", (new_id, doc["document_id"], _now(), doc["sort_order"]),
                        )
                new_root_id = mapping[topic_id]
                sibling_ids.insert(insert_at, new_root_id)
                reorder_siblings(target_parent_id, sibling_ids)
                return {"operation": "copy", "topic_id": new_root_id}

            old_parent_id = source["parent_topic_id"]
            connection.execute(
                "UPDATE topics SET parent_topic_id=?,updated_at=? WHERE id=?",
                (target_parent_id, _now(), topic_id),
            )
            sibling_ids.insert(insert_at, topic_id)
            reorder_siblings(target_parent_id, sibling_ids)

            if old_parent_id != target_parent_id:
                if old_parent_id is None:
                    old_siblings = connection.execute(
                        "SELECT id FROM topics WHERE library_id=? AND parent_topic_id IS NULL ORDER BY sort_order,name COLLATE NOCASE",
                        (library_id,),
                    ).fetchall()
                else:
                    old_siblings = connection.execute(
                        "SELECT id FROM topics WHERE library_id=? AND parent_topic_id=? ORDER BY sort_order,name COLLATE NOCASE",
                        (library_id, old_parent_id),
                    ).fetchall()
                reorder_siblings(old_parent_id, [row["id"] for row in old_siblings])
            return {"operation": "move", "topic_id": topic_id}

    def get_library_tree(self, library_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            library = connection.execute(
                "SELECT l.*,e.model_name AS embedder_name,e.model_path AS embedder_path,"
                "e.file_fingerprint AS embedder_fingerprint,e.file_size AS embedder_file_size,e.config_sha256 AS embedder_config_sha256,"
                "e.database_name AS embedder_database,e.metadata_json AS embedder_metadata_json "
                "FROM libraries l "
                "LEFT JOIN embedders e ON e.id=l.embedder_id WHERE l.id=?", (library_id,)
            ).fetchone()
            if library is None:
                raise KeyError("Library not found.")
            topic_rows = connection.execute(
                "SELECT * FROM topics WHERE library_id=? ORDER BY sort_order,name COLLATE NOCASE",
                (library_id,),
            ).fetchall()
            topic_docs = connection.execute(
                "SELECT td.topic_id,td.sort_order AS placement_order,d.* "
                "FROM topic_documents td JOIN documents d ON d.id=td.document_id "
                "JOIN topics t ON t.id=td.topic_id WHERE t.library_id=? "
                "ORDER BY td.topic_id,td.sort_order,d.source_path COLLATE NOCASE",
                (library_id,),
            ).fetchall()
            library_document_rows = connection.execute(
                "SELECT document_id,sort_order,is_root_reference FROM library_documents WHERE library_id=?",
                (library_id,),
            ).fetchall()
            library_document_orders = {row["document_id"]: row["sort_order"] for row in library_document_rows}
            root_reference_ids = {row["document_id"] for row in library_document_rows if row["is_root_reference"]}
            docs = connection.execute(
                "SELECT DISTINCT d.* FROM documents d WHERE "
                "EXISTS(SELECT 1 FROM library_documents ld WHERE ld.library_id=? AND ld.document_id=d.id) "
                "OR EXISTS(SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                "WHERE t.library_id=? AND td.document_id=d.id) "
                "ORDER BY d.source_path COLLATE NOCASE", (library_id, library_id),
            ).fetchall()
        doc_map = {row["id"]: dict(row) for row in docs}
        library_embedder_id = library["embedder_id"]
        for document_id, item in doc_map.items():
            item["is_root_reference"] = document_id in root_reference_ids
            item["file_name"] = Path(item.get("source_path") or item.get("text_path") or "Document").name
            profiles = self.list_index_profiles(document_id)
            # A document can be referenced by multiple libraries and therefore
            # have several ready profiles in the shared metadata store. The UI
            # must expose only the profile compatible with this library's
            # immutable embedder assignment; otherwise it offers foreign
            # profiles that save_chat_settings correctly rejects.
            if library_embedder_id:
                profiles = [
                    profile for profile in profiles
                    if str(profile.get("embedding_model") or "") == str(library_embedder_id)
                ]
            item["index_profiles"] = profiles
            item["index_profile_count"] = len(profiles)
            # Keep full paths internal for incremental indexing; the UI needs only the filename.
            item.pop("source_path", None)
            item.pop("text_path", None)
            item.pop("original_pdf_path", None)
        topics: dict[str, dict[str, Any]] = {
            row["id"]: {**dict(row), "is_virtual": bool(row["is_virtual"]), "children": [], "documents": []}
            for row in topic_rows
        }
        assigned: set[str] = set()
        for row in topic_docs:
            doc_id = row["id"]
            if row["topic_id"] in topics and doc_id in doc_map:
                topics[row["topic_id"]]["documents"].append(doc_map[doc_id])
                assigned.add(doc_id)
        roots: list[dict[str, Any]] = []
        for topic in topics.values():
            parent = topics.get(topic["parent_topic_id"])
            (parent["children"] if parent else roots).append(topic)
        unassigned = [
            doc for doc_id, doc in doc_map.items()
            if doc_id not in assigned or doc_id in root_reference_ids
        ]
        unassigned.sort(key=lambda doc: (library_document_orders.get(doc["id"], 0), doc.get("file_name", "").casefold()))

        def add_topic_chunk_totals(topic: dict[str, Any]) -> dict[tuple[str, str, str], int]:
            """Return unique ready profile chunk counts for this topic subtree."""
            profile_counts: dict[tuple[str, str, str], int] = {}
            for document in topic["documents"]:
                document_id = document["id"]
                profiles = document.get("index_profiles") or []
                if profiles:
                    for profile in profiles:
                        identity = (
                            document_id,
                            str(profile.get("embedding_model") or ""),
                            str(profile.get("chunker_version") or ""),
                        )
                        profile_counts[identity] = max(0, int(profile.get("chunk_count") or 0))
                elif document.get("index_status") == "ready" and document.get("active_index_version"):
                    # Compatibility for documents indexed before per-profile rows existed.
                    identity = (
                        document_id,
                        str(document.get("active_embedding_model") or document.get("embedding_model") or ""),
                        str(document.get("active_chunker_version") or "__active__"),
                    )
                    profile_counts[identity] = max(0, int(document.get("chunk_count") or 0))

            for child in topic["children"]:
                profile_counts.update(add_topic_chunk_totals(child))
            topic["chunk_count"] = sum(profile_counts.values())
            return profile_counts

        for root_topic in roots:
            add_topic_chunk_totals(root_topic)
        library_data = dict(library)
        if library_data.get("embedder_id"):
            library_data["embedder_name"] = self._expanded_embedder_name(
                str(library_data.get("embedder_name") or ""),
                str(library_data.get("embedder_path") or ""),
                library_data.get("embedder_metadata_json"),
            )
        library_data.pop("embedder_metadata_json", None)
        library_data["display_name"] = (
            f"{library_data['name']} · {library_data['embedder_name']}"
            if library_data.get("embedder_name") else str(library_data["name"])
        )
        return {"library": library_data, "topics": roots, "unassigned_documents": unassigned}

    def find_topic_filename_conflicts(
        self, library_id: str, plan: list[tuple[Path, str | None]],
    ) -> list[dict[str, Any]]:
        """Find different source paths with the same basename in one folder/topic.

        Topics (and the library root) behave like folders: a basename is unique
        inside one placement, but may be reused in another topic.
        """
        conflicts: list[dict[str, Any]] = []
        planned: dict[tuple[str, str], str] = {}
        existing_paths: dict[str, dict[str, str]] = {}
        reserved_names: dict[str, set[str]] = {}
        scope_names: dict[str, str] = {}

        with self._connection() as connection:
            for path, topic_id in plan:
                resolved = Path(path).expanduser().resolve()
                document_id = _stable_document_id(str(resolved))
                file_key = resolved.name.casefold()
                scope_id = str(topic_id or "__library_root__")
                scope_key = (scope_id, file_key)

                if scope_id not in existing_paths:
                    if topic_id:
                        topic = connection.execute(
                            "SELECT name FROM topics WHERE id=? AND library_id=?",
                            (topic_id, library_id),
                        ).fetchone()
                        if topic is None:
                            continue
                        scope_names[scope_id] = str(topic["name"])
                        rows = connection.execute(
                            "SELECT d.id,d.source_path FROM topic_documents td "
                            "JOIN documents d ON d.id=td.document_id WHERE td.topic_id=?",
                            (topic_id,),
                        ).fetchall()
                    else:
                        scope_names[scope_id] = "Library root"
                        rows = connection.execute(
                            "SELECT d.id,d.source_path FROM library_documents ld "
                            "JOIN documents d ON d.id=ld.document_id "
                            "WHERE ld.library_id=? AND ld.is_root_reference=1",
                            (library_id,),
                        ).fetchall()
                    existing_paths[scope_id] = {
                        Path(str(row["source_path"])).name.casefold(): str(row["source_path"])
                        for row in rows
                        if str(row["id"]) != document_id
                    }
                    reserved_names[scope_id] = set(existing_paths[scope_id])

                existing_path = existing_paths[scope_id].get(file_key)
                previous_planned = planned.get(scope_key)
                collision_path = None
                for candidate in (existing_path, previous_planned):
                    if candidate and Path(candidate).resolve() != resolved:
                        collision_path = candidate
                        break

                if collision_path:
                    stem, suffix = resolved.stem, resolved.suffix
                    number = 2
                    suggested = f"{stem} ({number}){suffix}"
                    while suggested.casefold() in reserved_names[scope_id] or (resolved.parent / suggested).exists():
                        number += 1
                        suggested = f"{stem} ({number}){suffix}"
                    reserved_names[scope_id].add(suggested.casefold())
                    conflicts.append({
                        "path": str(resolved),
                        "file_name": resolved.name,
                        "topic_id": topic_id,
                        "topic_name": scope_names[scope_id],
                        "existing_path": collision_path,
                        "suggested_name": suggested,
                    })
                    continue

                planned[scope_key] = str(resolved)
                reserved_names[scope_id].add(file_key)

        return conflicts
