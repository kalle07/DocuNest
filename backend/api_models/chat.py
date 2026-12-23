"""Request schemas for the chat API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """One browser chat request, optionally using reviewed retrieval queries."""

    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=100_000)
    knowledge_queries: list[str] | None = Field(default=None, min_length=1, max_length=3)


class QuerySuggestionsRequest(BaseModel):
    """Request three temporary, structured semantic-search query suggestions."""

    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=100_000)


class SystemPromptRequest(BaseModel):
    """Session-specific prompt edit, guarded against stale model-load writes."""

    system_prompt: str = Field(default="", max_length=20_000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    model_revision: int | None = Field(default=None, ge=0)


class ChatAttachmentModeRequest(BaseModel):
    """Select full-text pinning or isolated temporary embedding."""

    mode: Literal["pinned", "embedded"]
    message: str | None = Field(default=None, max_length=100_000)
