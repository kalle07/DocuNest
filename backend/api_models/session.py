"""Request schemas for the session API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class SessionRequest(BaseModel):
    """Identify a browser conversation."""

    session_id: str = Field(min_length=1, max_length=128)


class ThinkRequest(BaseModel):
    """Change reasoning mode for one browser conversation."""

    session_id: str = Field(min_length=1, max_length=128)
    enabled: bool


class MessageMutationRequest(BaseModel):
    """Identify one visible message and optionally supply replacement text."""

    session_id: str = Field(min_length=1, max_length=128)
    index: int = Field(ge=0)
    content: str | None = Field(default=None, max_length=100_000)


class ChatCreateRequest(BaseModel):
    """Create a new empty chat, optionally inside a folder."""

    folder_id: str | None = Field(default=None, max_length=128)
    title: str = Field(default="New chat", min_length=1, max_length=80)


class FolderCreateRequest(BaseModel):
    """Create a folder in the left-hand chat tree."""

    name: str = Field(min_length=1, max_length=80)
    parent_id: str | None = Field(default=None, max_length=128)


class ChatRenameRequest(BaseModel):
    """Rename a chat in the library."""

    title: str = Field(min_length=1, max_length=80)


class FolderRenameRequest(BaseModel):
    """Rename a folder in the library."""

    name: str = Field(min_length=1, max_length=80)


class LibraryTransferRequest(BaseModel):
    """Move or copy a chat/folder to the root or a target folder."""

    kind: Literal["chat", "folder"]
    item_id: str = Field(min_length=1, max_length=128)
    target_folder_id: str | None = Field(default=None, max_length=128)
    copy_item: bool = False
