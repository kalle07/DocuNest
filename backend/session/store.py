"""Thread-safe chat library with folders and conversation operations."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from ..storage.paths import APP_DATA_DIR
from .models import ChatSession
from .library import SessionLibraryMixin
from .persistence import SessionPersistenceMixin
from .transfers import SessionTransferMixin


class SessionStore(SessionTransferMixin, SessionLibraryMixin, SessionPersistenceMixin):
    """Thread-safe persistent chat library with folders and conversations.

    Library management, atomic persistence and transfer operations are
    provided by focused mixins; this class owns shared state and composition.
    """

    def __init__(self, storage_dir: str | Path | None = None) -> None:
        self._storage_dir = Path(storage_dir) if storage_dir else (
            APP_DATA_DIR / "chat_library"
        )
        self._conversation_dir = self._storage_dir / "conversations"
        self._index_path = self._storage_dir / "library.json"
        self._sessions: dict[str, ChatSession] = {}
        self._folders: dict[str, dict[str, Any]] = {}
        self._chats: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._load_library()
