"""Request schemas for the shared long-running operation API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OperationStartRequest(BaseModel):
    """Describe a cancellable frontend operation before its work request starts."""

    kind: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_.-]*$")
    scope: str | None = Field(default=None, max_length=128)


class OperationFinishRequest(BaseModel):
    """Report the client-observed result after the associated request has settled."""

    outcome: Literal["completed", "failed"] = "completed"
    message: str = Field(default="", max_length=500)
