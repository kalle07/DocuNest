"""Persistent chat session API with library, persistence and transfer layers."""

from .models import ChatSession
from typing import Any

from .store import SessionStore


def get_session_store(application: Any) -> SessionStore:
    """Resolve the single SessionStore owned by the FastAPI application.

    The provider is authoritative when present; ``state.sessions`` remains the
    compatibility fallback for tests and small integrations that construct an
    application without the standard lifespan.
    """
    provider = getattr(application.state, "session_store_provider", None)
    if callable(provider):
        return provider()
    return application.state.sessions


__all__ = ["ChatSession", "SessionStore", "get_session_store"]
