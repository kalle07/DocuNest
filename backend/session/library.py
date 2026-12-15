"""Chat and folder library operations for persistent sessions."""

from __future__ import annotations

import uuid
from typing import Any

from .models import ChatSession, _clean_title, _now


class SessionLibraryMixin:
    """Manage chat and folder metadata using the owning SessionStore state.

    Persistence helpers, storage paths and the re-entrant lock are supplied
    by the composed :class:`SessionStore`; this mixin owns library operations.
    """

    def _ensure_chat_locked(
            self,
            chat_id: str,
            *,
            title: str = "New chat",
            folder_id: str | None = None,
        ) -> dict[str, Any]:
            if folder_id is not None and folder_id not in self._folders:
                raise KeyError("Folder not found.")
            metadata = self._chats.get(chat_id)
            if metadata is None:
                now = _now()
                metadata = {
                    "id": chat_id,
                    "title": _clean_title(title, fallback="New chat"),
                    "folder_id": folder_id,
                    "created_at": now,
                    "updated_at": now,
                }
                self._chats[chat_id] = metadata
                self._load_session_locked(chat_id)
                self._write_session_locked(chat_id)
                self._save_library_locked()
            return dict(metadata)

    def get(self, session_id: str) -> ChatSession:
            """Get or create a conversation by its session/chat ID."""
            with self._lock:
                self._ensure_chat_locked(session_id)
                return self._load_session_locked(session_id)

    def ensure_chat(self, chat_id: str, *, title: str = "New chat") -> dict[str, Any]:
            """Register an existing browser session as a chat during migration."""
            with self._lock:
                self._ensure_chat_locked(chat_id, title=title)
                return dict(self._chats[chat_id])

    def get_chat_metadata(self, chat_id: str) -> dict[str, Any] | None:
            """Return chat metadata without creating or changing the chat."""
            with self._lock:
                metadata = self._chats.get(str(chat_id))
                return dict(metadata) if metadata is not None else None

    def get_chat_folder_id(self, chat_id: str) -> str | None:
            """Return the topic/folder directly containing a chat, if any."""
            with self._lock:
                metadata = self._chats.get(str(chat_id))
                folder_id = metadata.get("folder_id") if metadata else None
                return str(folder_id) if folder_id else None

    def get_chat_ids_for_folder(self, folder_id: str) -> list[str]:
            """Return chats directly owned by a topic, in stable creation order."""
            with self._lock:
                matching = [
                    (chat_id, chat)
                    for chat_id, chat in self._chats.items()
                    if chat.get("folder_id") == str(folder_id)
                ]
                # Python's sort is stable, so chats created in the same
                # timestamp second retain their SessionStore insertion order.
                matching.sort(key=lambda item: item[1].get("created_at", ""))
                return [chat_id for chat_id, _chat in matching]

    def create_folder(self, name: str, *, parent_id: str | None = None) -> dict[str, Any]:
            """Create a folder at the root or inside another folder."""
            clean_name = _clean_title(name, fallback="")
            if not clean_name:
                raise ValueError("Folder name cannot be empty.")
            with self._lock:
                if parent_id is not None and parent_id not in self._folders:
                    raise KeyError("Parent folder not found.")
                folder_id = uuid.uuid4().hex
                now = _now()
                folder = {
                    "id": folder_id,
                    "name": clean_name,
                    "parent_id": parent_id,
                    "created_at": now,
                    "updated_at": now,
                }
                self._folders[folder_id] = folder
                self._save_library_locked()
                return dict(folder)

    def create_chat(self, *, folder_id: str | None = None, title: str = "New chat") -> dict[str, Any]:
            """Create a new empty conversation, optionally inside a folder."""
            with self._lock:
                chat_id = uuid.uuid4().hex
                metadata = self._ensure_chat_locked(chat_id, title=title, folder_id=folder_id)
                return dict(metadata)

    def rename_chat(self, chat_id: str, title: str) -> dict[str, Any]:
            clean_title = _clean_title(title, fallback="")
            if not clean_title:
                raise ValueError("Chat name cannot be empty.")
            with self._lock:
                metadata = self._chats.get(chat_id)
                if metadata is None:
                    raise KeyError("Chat not found.")
                metadata["title"] = clean_title
                metadata["updated_at"] = _now()
                self._save_library_locked()
                return dict(metadata)

    def rename_folder(self, folder_id: str, name: str) -> dict[str, Any]:
            clean_name = _clean_title(name, fallback="")
            if not clean_name:
                raise ValueError("Folder name cannot be empty.")
            with self._lock:
                folder = self._folders.get(folder_id)
                if folder is None:
                    raise KeyError("Folder not found.")
                folder["name"] = clean_name
                folder["updated_at"] = _now()
                self._save_library_locked()
                return dict(folder)

    def update_chat_title_from_message(self, chat_id: str, message: str) -> None:
            """Automatically name a New chat from its first user prompt."""
            with self._lock:
                metadata = self._chats.get(chat_id)
                if metadata is None or metadata["title"] != "New chat":
                    return
                title = _clean_title(message, fallback="New chat")
                if title != "New chat":
                    metadata["title"] = title
                    metadata["updated_at"] = _now()
                    self._save_library_locked()

    def save_session(self, chat_id: str) -> None:
            """Persist one conversation after a mutation or completed generation."""
            with self._lock:
                if chat_id not in self._chats:
                    self._ensure_chat_locked(chat_id)
                metadata = self._chats[chat_id]
                metadata["updated_at"] = _now()
                self._write_session_locked(chat_id)
                self._save_library_locked()

    def _folder_descendants_locked(self, folder_id: str) -> set[str]:
            descendants = {folder_id}
            changed = True
            while changed:
                changed = False
                for folder in self._folders.values():
                    if folder.get("parent_id") in descendants and folder["id"] not in descendants:
                        descendants.add(folder["id"])
                        changed = True
            return descendants

    def chat_ids(self) -> list[str]:
            """Return the IDs of all chats currently registered in the library."""
            with self._lock:
                return list(self._chats)

    def garbage_collect_orphan_conversation_files(self, *, dry_run: bool = True) -> list[str]:
            """Find/remove conversation JSON files absent from the chat library index."""
            with self._lock:
                valid_ids = set(self._chats)
                if not self._conversation_dir.is_dir():
                    return []
                orphan_paths = [
                    path for path in self._conversation_dir.glob("*.json")
                    if path.stem not in valid_ids
                ]
                if not dry_run:
                    for path in orphan_paths:
                        path.unlink(missing_ok=True)
                return [path.name for path in orphan_paths]

    def delete_chat(self, chat_id: str) -> dict[str, Any]:
            """Permanently delete one conversation and its persisted history."""
            with self._lock:
                path = self._conversation_path(chat_id)
                metadata = self._chats.get(chat_id)
                if metadata is None:
                    raise KeyError("Chat not found.")
                path.unlink(missing_ok=True)
                self._chats.pop(chat_id, None)
                self._sessions.pop(chat_id, None)
                self._save_library_locked()
                return {"id": chat_id, "deleted": True, "title": metadata["title"],
                        "deleted_chat_ids": [chat_id]}

    def delete_folder(self, folder_id: str) -> dict[str, Any]:
            """Delete a folder and every nested folder/chat beneath it."""
            with self._lock:
                if folder_id not in self._folders:
                    raise KeyError("Folder not found.")
                folder_ids = self._folder_descendants_locked(folder_id)
                chat_ids = [
                    chat_id for chat_id, chat in self._chats.items()
                    if chat.get("folder_id") in folder_ids
                ]
                chat_paths = {chat_id: self._conversation_path(chat_id) for chat_id in chat_ids}
                for chat_id in chat_ids:
                    chat_paths[chat_id].unlink(missing_ok=True)
                    self._chats.pop(chat_id, None)
                    self._sessions.pop(chat_id, None)
                for nested_id in folder_ids:
                    self._folders.pop(nested_id, None)
                self._save_library_locked()
                return {
                    "id": folder_id,
                    "deleted": True,
                    "deleted_folders": len(folder_ids),
                    "deleted_folder_ids": sorted(folder_ids),
                    "deleted_chats": len(chat_ids),
                    "deleted_chat_ids": chat_ids,
                }

    def list_library(self) -> dict[str, Any]:
            """Return a recursively nested, tree-friendly library snapshot."""
            with self._lock:
                chats = [dict(chat) for chat in self._chats.values()]
                folders = [dict(folder) for folder in self._folders.values()]
            chats.sort(key=lambda item: item["updated_at"], reverse=True)
            chats_by_folder: dict[str | None, list[dict[str, Any]]] = {}
            folders_by_parent: dict[str | None, list[dict[str, Any]]] = {}
            for chat in chats:
                chats_by_folder.setdefault(chat.get("folder_id"), []).append(chat)
            for folder in folders:
                folders_by_parent.setdefault(folder.get("parent_id"), []).append(folder)
            for group in folders_by_parent.values():
                group.sort(key=lambda item: item["name"].casefold())

            def build_folder(folder: dict[str, Any]) -> dict[str, Any]:
                folder_id = folder["id"]
                return {
                    **folder,
                    "chats": chats_by_folder.get(folder_id, []),
                    "children": [
                        build_folder(child)
                        for child in folders_by_parent.get(folder_id, [])
                    ],
                }

            root_folders = [build_folder(folder) for folder in folders_by_parent.get(None, [])]
            return {
                "folders": root_folders,
                "root_chats": chats_by_folder.get(None, []),
                "chat_count": len(chats),
                "folder_count": len(folders),
            }
