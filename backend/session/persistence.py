"""Atomic persistence and compatibility loading for chat sessions."""

from __future__ import annotations

import json
import os
from pathlib import Path
import uuid
from typing import Any

from .models import ChatSession, _clean_title, _now


class SessionPersistenceMixin:
    """Persistence operations used by :class:`SessionStore`.

    The mixin owns file formats and atomic writes, while the store owns
    the in-memory library/folder operations and synchronization policy.
    """

    @staticmethod
    def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _load_library(self) -> None:
        if not self._index_path.is_file():
            return
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # Do not silently overwrite a damaged library index. Keep the
            # application usable and leave the original file for recovery.
            return
        if not isinstance(raw, dict):
            return
        folders = raw.get("folders", [])
        chats = raw.get("chats", [])
        if isinstance(folders, list):
            for folder in folders:
                if isinstance(folder, dict) and folder.get("id") and folder.get("name"):
                    self._folders[str(folder["id"])] = {
                        "id": str(folder["id"]),
                        "name": _clean_title(str(folder["name"]), fallback="Folder"),
                        "parent_id": (
                            str(folder.get("parent_id"))
                            if folder.get("parent_id") is not None
                            else None
                        ),
                        "created_at": str(folder.get("created_at") or _now()),
                        "updated_at": str(folder.get("updated_at") or _now()),
                    }
        # Repair orphaned or cyclic parent references from older/corrupt indexes.
        for folder in self._folders.values():
            parent_id = folder.get("parent_id")
            if parent_id not in self._folders or parent_id == folder["id"]:
                folder["parent_id"] = None
        for folder in self._folders.values():
            seen = {folder["id"]}
            parent_id = folder.get("parent_id")
            while parent_id is not None:
                if parent_id in seen:
                    folder["parent_id"] = None
                    break
                seen.add(parent_id)
                parent = self._folders.get(parent_id)
                parent_id = parent.get("parent_id") if parent else None

        if isinstance(chats, list):
            for chat in chats:
                if not isinstance(chat, dict) or not chat.get("id"):
                    continue
                chat_id = str(chat["id"])
                folder_id = chat.get("folder_id")
                if folder_id is not None and str(folder_id) not in self._folders:
                    folder_id = None
                self._chats[chat_id] = {
                    "id": chat_id,
                    "title": _clean_title(str(chat.get("title") or ""), fallback="New chat"),
                    "folder_id": str(folder_id) if folder_id is not None else None,
                    "created_at": str(chat.get("created_at") or _now()),
                    "updated_at": str(chat.get("updated_at") or _now()),
                }

    def _save_library_locked(self) -> None:
        self._atomic_json_write(self._index_path, {
            "version": 1,
            "folders": list(self._folders.values()),
            "chats": list(self._chats.values()),
        })

    def _conversation_path(self, chat_id: str) -> Path:
        # Chat IDs are generated UUIDs; this check also protects paths exposed
        # through the local HTTP API from traversal attempts.
        if (
            not chat_id
            or len(chat_id) > 128
            or not all(character.isalnum() or character in "-_" for character in chat_id)
        ):
            raise ValueError("Invalid chat ID.")
        return self._conversation_dir / f"{chat_id}.json"

    def _load_session_locked(self, chat_id: str) -> ChatSession:
        existing = self._sessions.get(chat_id)
        if existing is not None:
            return existing

        session = ChatSession()
        path = self._conversation_path(chat_id)
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    thinking = payload.get("thinking_enabled")
                    if isinstance(thinking, bool):
                        session.thinking_enabled = thinking
                    messages = payload.get("messages")
                    if isinstance(messages, list) and messages:
                        valid = []
                        for item in messages:
                            if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
                                continue
                            restored = {"role": str(item["role"]), "content": str(item.get("content", ""))}
                            if item.get("role") == "user":
                                turn_id = item.get("turn_id")
                                restored["turn_id"] = (
                                    str(turn_id) if isinstance(turn_id, str) and turn_id else uuid.uuid4().hex
                                )
                                passages = item.get("retrieved_passages")
                                if isinstance(passages, list):
                                    restored["retrieved_passages"] = [
                                        source for source in passages
                                        if isinstance(source, dict) and str(source.get("text") or "").strip()
                                    ]
                                chat_passages = item.get("chat_context_passages")
                                if isinstance(chat_passages, list):
                                    restored["chat_context_passages"] = [
                                        source for source in chat_passages
                                        if isinstance(source, dict) and str(source.get("text") or "").strip()
                                    ]
                                retrieval_id = item.get("retrieval_id")
                                if isinstance(retrieval_id, str):
                                    restored["retrieval_id"] = retrieval_id
                                if item.get("knowledge_search_performed") is True:
                                    restored["knowledge_search_performed"] = True
                            if item.get("role") == "assistant":
                                thinking = item.get("thinking")
                                if isinstance(thinking, str) and thinking:
                                    restored["thinking"] = thinking
                                plagiarism_findings = item.get("plagiarism_findings")
                                if isinstance(plagiarism_findings, dict):
                                    restored["plagiarism_findings"] = plagiarism_findings
                                sources = item.get("sources")
                                if isinstance(sources, list):
                                    restored["sources"] = [
                                        source for source in sources
                                        if isinstance(source, dict) and str(source.get("text") or "").strip()
                                    ]
                                retrieval_id = item.get("retrieval_id")
                                if isinstance(retrieval_id, str):
                                    restored["retrieval_id"] = retrieval_id
                                retrieval_turn_id = item.get("retrieval_turn_id")
                                if isinstance(retrieval_turn_id, str):
                                    restored["retrieval_turn_id"] = retrieval_turn_id
                                if item.get("knowledge_search_performed") is True:
                                    restored["knowledge_search_performed"] = True
                                # Retain this marker only to recognize old duplicated
                                # "latest source set reused" records during migration.
                                if item.get("source_context_reused") is True:
                                    restored["source_context_reused"] = True
                                stats = item.get("stats")
                                if isinstance(stats, dict):
                                    restored["stats"] = {
                                        key: value for key, value in stats.items()
                                        if key in {
                                            "speed_tokens_per_second", "context_used",
                                            "context_left", "context_size",
                                            "context_prompt_is_estimate", "generation_seconds"
                                        }
                                    }
                            valid.append(restored)
                        if valid and valid[0]["role"] == "system":
                            # Migrate the previous assistant-owned source snapshots
                            # to the user turn that caused each retrieval. This keeps
                            # existing conversations compatible with turn-scoped RAG.
                            latest_retrieval_turn_id: str | None = None
                            retrieval_turns_by_id: dict[str, str] = {}
                            for index, assistant in enumerate(valid):
                                if assistant.get("role") != "assistant":
                                    continue
                                retrieval_id = assistant.get("retrieval_id")
                                if assistant.get("source_context_reused") is True:
                                    # Legacy follow-up answers copied the same source
                                    # snapshots. Link those display copies to the
                                    # original retrieval turn, but do not duplicate
                                    # their passages in the reconstructed prompt.
                                    linked_turn_id = (
                                        retrieval_turns_by_id.get(retrieval_id)
                                        if isinstance(retrieval_id, str) else None
                                    ) or latest_retrieval_turn_id
                                    if linked_turn_id:
                                        assistant.setdefault("retrieval_turn_id", linked_turn_id)
                                    continue
                                sources = assistant.get("sources")
                                if isinstance(sources, list) and sources:
                                    if index == 0 or valid[index - 1].get("role") != "user":
                                        continue
                                    user_turn = valid[index - 1]
                                    turn_id = str(user_turn.get("turn_id") or uuid.uuid4().hex)
                                    user_turn["turn_id"] = turn_id
                                    if not user_turn.get("retrieved_passages"):
                                        user_turn["retrieved_passages"] = list(sources)
                                    assistant.setdefault("retrieval_turn_id", turn_id)
                                    latest_retrieval_turn_id = turn_id
                                    if isinstance(retrieval_id, str):
                                        retrieval_turns_by_id[retrieval_id] = turn_id
                                elif (
                                    assistant.get("knowledge_search_performed") is True
                                    or isinstance(assistant.get("plagiarism_findings"), dict)
                                ):
                                    # A plagiarism comparison is turn-scoped display
                                    # metadata too, even though it has no ordinary
                                    # retrieved-source list to migrate.
                                    if index > 0 and valid[index - 1].get("role") == "user":
                                        user_turn = valid[index - 1]
                                        turn_id = str(user_turn.get("turn_id") or uuid.uuid4().hex)
                                        user_turn["turn_id"] = turn_id
                                        assistant.setdefault("retrieval_turn_id", turn_id)
                                    latest_retrieval_turn_id = None
                            session.messages = valid
                    session.last_speed_tokens_per_second = payload.get("last_speed_tokens_per_second")
                    session.last_context_used = float(payload.get("last_context_used") or 0.0)
                    session.last_context_is_estimate = bool(payload.get("last_context_is_estimate", False))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                # Preserve the corrupt file for manual recovery; open an empty
                # session rather than preventing the chat application starting.
                pass
        self._sessions[chat_id] = session
        return session

    def _write_session_locked(self, chat_id: str) -> None:
        session = self._sessions.get(chat_id)
        if session is None:
            return
        with session.lock:
            payload = {
                "thinking_enabled": session.thinking_enabled,
                "messages": session.messages,
                "last_speed_tokens_per_second": session.last_speed_tokens_per_second,
                "last_context_used": session.last_context_used,
                "last_context_is_estimate": session.last_context_is_estimate,
            }
            self._atomic_json_write(self._conversation_path(chat_id), payload)


    def save_all(self) -> None:
        """Persist all currently instantiated sessions (used on clean shutdown)."""
        with self._lock:
            for chat_id in list(self._sessions):
                self._write_session_locked(chat_id)
            self._save_library_locked()
