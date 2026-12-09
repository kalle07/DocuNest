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
