"""Public SQLite metadata and relationship store facade.

Domain operations live in focused mixins while this class preserves the
stable ``KnowledgeStore`` import path and shared database lifecycle.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from .knowledge_store_database import KnowledgeStoreDatabase
from .knowledge_store_ops.chat_knowledge import ChatKnowledgeOperations
from .knowledge_store_ops.documents import DocumentOperations
from .knowledge_store_ops.index_profiles import IndexProfileOperations
from .knowledge_store_ops.ingestion_jobs import IngestionJobOperations
from .knowledge_store_ops.library import LibraryOperations
from .knowledge_store_ops.topics import TopicOperations


class KnowledgeStore(
    LibraryOperations,
    TopicOperations,
    DocumentOperations,
    IndexProfileOperations,
    ChatKnowledgeOperations,
    IngestionJobOperations,
    KnowledgeStoreDatabase,
):
    """Transactional SQLite metadata store with a stable public interface."""

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def set_chat_folder_resolver(self, resolver: Any, members_resolver: Any = None) -> None:
        """Bind chat-folder lookup and membership for retrieval-context routing.

        A chat with no folder owns a private context. A chat inside a topic
        (represented by a SessionStore folder) shares that topic's context.
        """
        self._chat_folder_resolver = resolver if callable(resolver) else None
        self._chat_folder_members_resolver = (
            members_resolver if callable(members_resolver) else None
        )

    def _retrieval_context_chat_ids(self, chat_id: str) -> list[str]:
        owner_type, owner_id, _context_id = self._retrieval_context_owner(chat_id)
        if owner_type == "topic":
            resolver = getattr(self, "_chat_folder_members_resolver", None)
            if callable(resolver):
                members = [str(item) for item in resolver(owner_id) if str(item)]
                if chat_id not in members:
                    members.append(str(chat_id))
                return list(dict.fromkeys(members))
        return [str(chat_id)]

    def _retrieval_context_owner(self, chat_id: str) -> tuple[str, str, str]:
        folder_id = None
        resolver = getattr(self, "_chat_folder_resolver", None)
        if callable(resolver):
            folder_id = resolver(str(chat_id))
        if folder_id:
            owner_type, owner_id = "topic", str(folder_id)
        else:
            owner_type, owner_id = "chat", str(chat_id)
        return owner_type, owner_id, f"{owner_type}:{owner_id}"
