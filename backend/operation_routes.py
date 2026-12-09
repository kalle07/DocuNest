"""Shared operation lifecycle and cancellation endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from .api_models.operations import OperationFinishRequest, OperationStartRequest
from .operations import (
    OperationNotActiveError,
    OperationNotFoundError,
    OperationRegistry,
)

router = APIRouter()


def _operation_registry(application: Any) -> OperationRegistry:
    """Return the application's shared operation registry."""
    registry = getattr(application.state, "operation_registry", None)
    if registry is None:
        registry = OperationRegistry()
        application.state.operation_registry = registry
    return registry


@router.post("/api/operations")
def start_operation(body: OperationStartRequest, request: Request) -> dict[str, Any]:
    """Register a single cancellable operation and return its opaque ID."""
    operation = _operation_registry(request.app).start(body.kind, scope=body.scope)
    return _operation_registry(request.app).snapshot(operation.operation_id)


@router.get("/api/operations")
def list_operations(
    request: Request, active_only: bool = True
) -> dict[str, Any]:
    """List active operations or the bounded operation history."""
    return {
        "operations": _operation_registry(request.app).list(active_only=active_only)
    }


@router.post("/api/operations/{operation_id}/running")
def mark_operation_running(operation_id: str, request: Request) -> dict[str, Any]:
    """Mark work as running when its registered request is dispatched."""
    try:
        operation = _operation_registry(request.app).mark_running(operation_id)
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Operation not found.") from exc
    except OperationNotActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _operation_registry(request.app).snapshot(operation.operation_id)


@router.get("/api/operations/{operation_id}")
def get_operation(
    operation_id: str, request: Request, after_sequence: int = 0,
) -> dict[str, Any]:
    """Return latest state and events newer than an optional sequence cursor."""
    try:
        return _operation_registry(request.app).snapshot(
            operation_id, after_event_sequence=max(0, after_sequence),
        )
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Operation not found.") from exc


@router.post("/api/operations/{operation_id}/cancel")
def cancel_operation(operation_id: str, request: Request) -> dict[str, Any]:
    """Request cancellation without pretending native work has already stopped."""
    try:
        registry = _operation_registry(request.app)
        current = registry.get(operation_id)
        if current.kind == "knowledge.ingestion":
            # Ingestion jobs also expose their durable queue status. Route the
            # shared Stop action through the service so both that status and
            # the operation registry transition together.
            service = getattr(request.app.state, "knowledge", None)
            if service is not None:
                cancellation = service.cancel_ingestion_by_operation(operation_id, registry)
                if cancellation.get("status") == "not_found":
                    registry.request_cancel(operation_id)
                    registry.finish(
                        operation_id, outcome="completed",
                        message="Ingestion cancelled before a queue job was created.",
                    )
            else:
                registry.request_cancel(operation_id)
                registry.finish(
                    operation_id, outcome="completed",
                    message="Ingestion cancelled before a queue job was created.",
                )
        else:
            registry.request_cancel(operation_id)
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Operation not found.") from exc
    return registry.snapshot(operation_id)


@router.post("/api/operations/{operation_id}/finish")
def finish_operation(
    operation_id: str,
    body: OperationFinishRequest,
    request: Request,
) -> dict[str, Any]:
    """Finalize an operation after its request/worker has actually settled."""
    registry = _operation_registry(request.app)
    try:
        # This client-side acknowledgement can complete ordinary work, but a
        # pending cancellation is left for the backend worker to finalize.
        operation = registry.finish_if_not_cancelled(
            operation_id,
            outcome=body.outcome,
            message=body.message,
        )
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Operation not found.") from exc
    except OperationNotActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return registry.snapshot(operation.operation_id)
