"""Chat/folder copy, transfer and retrieval-reference remapping."""

from __future__ import annotations

import json
import uuid
from typing import Any

from .models import _clean_title, _now


class SessionTransferMixin:
    """Transfer conversations and folder trees using SessionStore state.

    The owning store supplies synchronization, persistence and library
    state. These operations only orchestrate copies, moves and ID remaps.
    """

    def _copy_chat_locked(
        self,
        chat_id: str,
        *,
        folder_id: str | None,
        persist_index: bool = True,
    ) -> dict[str, Any]:
        source = self._chats.get(chat_id)
        if source is None:
            raise KeyError("Chat not found.")
        if folder_id is not None and folder_id not in self._folders:
            raise KeyError("Target folder not found.")

        # Materialize and persist the latest in-memory history before copying.
        self._load_session_locked(chat_id)
        self._write_session_locked(chat_id)
        new_id = uuid.uuid4().hex
        now = _now()
        copied = {
            "id": new_id,
            "title": _clean_title(f"{source['title']} (copy)", fallback="New chat"),
            "folder_id": folder_id,
            "created_at": now,
            "updated_at": now,
        }
        self._chats[new_id] = copied
        source_path = self._conversation_path(chat_id)
        target_path = self._conversation_path(new_id)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if source_path.is_file():
            payload = json.loads(source_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                payload = {}
            self._atomic_json_write(target_path, payload)
        else:
            self._load_session_locked(new_id)
            self._write_session_locked(new_id)
        if persist_index:
            self._save_library_locked()
        return dict(copied)


    def remap_retrieval_ids(self, chat_id: str, retrieval_id_map: dict[str, str]) -> None:
        """Replace retrieval IDs in a copied transcript without altering its source."""
        if not retrieval_id_map:
            return
        with self._lock:
            path = self._conversation_path(chat_id)
            if path.is_file():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    payload = None
                if isinstance(payload, dict):
                    self._remap_retrieval_values(payload, retrieval_id_map)
                    self._atomic_json_write(path, payload)

            session = self._sessions.get(chat_id)
            if session is not None:
                with session.lock:
                    self._remap_retrieval_values(session.messages, retrieval_id_map)
                    self._write_session_locked(chat_id)


    @staticmethod
    def _remap_retrieval_values(value: Any, retrieval_id_map: dict[str, str]) -> None:
        """Recursively replace persisted retrieval-id fields in JSON structures."""
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if key in {"retrieval_id", "x_retrieval_id"} and isinstance(item, str):
                    value[key] = retrieval_id_map.get(item, item)
                else:
                    SessionTransferMixin._remap_retrieval_values(item, retrieval_id_map)
        elif isinstance(value, list):
            for item in value:
                SessionTransferMixin._remap_retrieval_values(item, retrieval_id_map)


    def transfer_chat(
        self,
        chat_id: str,
        *,
        target_folder_id: str | None,
        copy: bool = False,
    ) -> dict[str, Any]:
        """Move or copy one chat to a folder or to the library root."""
        with self._lock:
            if chat_id not in self._chats:
                raise KeyError("Chat not found.")
            if target_folder_id is not None and target_folder_id not in self._folders:
                raise KeyError("Target folder not found.")
            if copy:
                result = self._copy_chat_locked(chat_id, folder_id=target_folder_id)
                return {
                    "kind": "chat", "operation": "copy", "item": result,
                    "chat_id_map": {chat_id: result["id"]},
                }
            metadata = self._chats[chat_id]
            previous = metadata.get("folder_id")
            metadata["folder_id"] = target_folder_id
            metadata["updated_at"] = _now()
            self._save_library_locked()
            return {
                "kind": "chat", "operation": "move", "item": dict(metadata),
                "changed": previous != target_folder_id,
            }


    def _copy_folder_tree_locked(
        self,
        folder_id: str,
        *,
        parent_id: str | None,
        name_suffix: str = " (copy)",
        chat_id_map: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        source = self._folders.get(folder_id)
        if source is None:
            raise KeyError("Folder not found.")
        if chat_id_map is None:
            chat_id_map = {}
        new_id = uuid.uuid4().hex
        now = _now()
        self._folders[new_id] = {
            "id": new_id,
            "name": _clean_title(f"{source['name']}{name_suffix}", fallback="Folder"),
            "parent_id": parent_id,
            "created_at": now,
            "updated_at": now,
        }
        copied_chats = []
        for chat_id, chat in list(self._chats.items()):
            if chat.get("folder_id") == folder_id:
                copied_chat = self._copy_chat_locked(
                    chat_id, folder_id=new_id, persist_index=False
                )
                copied_chats.append(copied_chat)
                chat_id_map[chat_id] = copied_chat["id"]
        copied_children = []
        for child_id, child in list(self._folders.items()):
            if child.get("parent_id") == folder_id and child_id != new_id:
                copied_children.append(
                    self._copy_folder_tree_locked(
                        child_id, parent_id=new_id, chat_id_map=chat_id_map
                    )
                )
        return {
            "id": new_id,
            "name": self._folders[new_id]["name"],
            "parent_id": parent_id,
            "chats": copied_chats,
            "children": copied_children,
        }


    def transfer_folder(
        self,
        folder_id: str,
        *,
        target_parent_id: str | None,
        copy: bool = False,
    ) -> dict[str, Any]:
        """Move/copy a folder subtree; reject self/descendant moves."""
        with self._lock:
            folder = self._folders.get(folder_id)
            if folder is None:
                raise KeyError("Folder not found.")
            if target_parent_id is not None and target_parent_id not in self._folders:
                raise KeyError("Target folder not found.")
            descendants = self._folder_descendants_locked(folder_id)
            if not copy and target_parent_id in descendants:
                raise ValueError("A folder cannot be moved into itself or one of its descendants.")
            if copy:
                if target_parent_id in descendants:
                    raise ValueError("A folder cannot be copied into itself or one of its descendants.")
                chat_id_map: dict[str, str] = {}
                copied = self._copy_folder_tree_locked(
                    folder_id, parent_id=target_parent_id, chat_id_map=chat_id_map
                )
                self._save_library_locked()
                return {
                    "kind": "folder", "operation": "copy", "item": copied,
                    "chat_id_map": chat_id_map,
                }

            previous = folder.get("parent_id")
            folder["parent_id"] = target_parent_id
            folder["updated_at"] = _now()
            self._save_library_locked()
            return {
                "kind": "folder", "operation": "move", "item": dict(folder),
                "changed": previous != target_parent_id,
            }
