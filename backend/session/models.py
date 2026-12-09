"""Session data models and small metadata helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any

from ..chat.templates import build_messages
from ..config import ENABLE_THINKING


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_title(value: str, *, fallback: str) -> str:
    title = " ".join(str(value).split()).strip()
    return title[:80] if title else fallback


@dataclass
class ChatSession:
    """One conversation and its thinking preference."""

    thinking_enabled: bool = ENABLE_THINKING
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_speed_tokens_per_second: float | None = None
    last_context_used: float = 0.0
    last_context_is_estimate: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        self.reset_messages()

    def reset_messages(self) -> None:
        """Clear conversation turns but retain the thinking preference."""
        initial = build_messages("", self.thinking_enabled)
        self.messages = [initial[0]]
        self.last_speed_tokens_per_second = None
        self.last_context_used = 0.0
        self.last_context_is_estimate = False

    def set_thinking(self, enabled: bool) -> None:
        """Change thinking mode and refresh the system message."""
        self.thinking_enabled = enabled
        self.messages[0] = build_messages("", enabled)[0]

    def invalidate_context_usage(self) -> None:
        """Clear stale usage after history changes; never store an estimate."""
        self.last_context_used = 0.0
        self.last_context_is_estimate = False
        self.last_speed_tokens_per_second = None
