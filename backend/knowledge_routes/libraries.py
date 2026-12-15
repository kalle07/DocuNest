"""Library, topic and document management endpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..api_models.knowledge import (
    KnowledgeDocumentTransferRequest, KnowledgeLibraryRequest,
    KnowledgeLibraryActivateRequest, KnowledgeLibraryEmbedderAssignmentRequest,
    KnowledgeLibraryCreateFromSelectionRequest, KnowledgeRenameRequest,
    KnowledgeTopicRequest, KnowledgeTopicsDeleteRequest, KnowledgeTopicTransferRequest,
)
from .common import (
    _finish_knowledge_operation, _knowledge_operation_check,
    _knowledge_operation_commit, _knowledge_operation_context, _knowledge_operation_progress,
    _knowledge_service, _embedder_lifecycle_progress_message,
)
from ..operations import OperationCancelledError
from ..knowledge_models import EmbedderNativeLoadError

router = APIRouter()
logger = logging.getLogger(__name__)

@router.get("/api/knowledge/libraries")
def knowledge_list_libraries(request: Request) -> dict[str, Any]:
    return {"libraries": _knowledge_service(request.app).list_libraries()}


@router.get("/api/knowledge/embedders/{embedder_id}/default-library")
def knowledge_default_library_for_embedder(embedder_id: str, request: Request) -> dict[str, Any]:
    service = _knowledge_service(request.app)
    try:
        return {"library": service.default_library_for_embedder(embedder_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/knowledge/libraries/create-from-selection")
def knowledge_create_library_from_selection(
    body: KnowledgeLibraryCreateFromSelectionRequest, request: Request,
) -> dict[str, Any]:
    service = _knowledge_service(request.app)
    try:
        return service.create_library_from_selection(
            name=body.name,
            target_embedder_id=body.target_embedder_id,
            source_library_id=body.source_library_id,
            topic_ids=body.topic_ids,
            document_ids=body.document_ids,
            new_file_paths=body.new_file_paths,
            new_topic_names=body.new_topic_names,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/knowledge/libraries")
def knowledge_create_library(body: KnowledgeLibraryRequest, request: Request) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.embedder.activate")
    outcome, message = "failed", "Library creation/profile activation failed."
    try:
        _knowledge_operation_check(context)
        kwargs = {}
        if context:
            kwargs = {
                "n_gpu_layers": body.n_gpu_layers,
                "operation_check": lambda: _knowledge_operation_check(context),
                "operation_commit": lambda action: _knowledge_operation_commit(
                    context, action, phase="committing_embedder_profile"
                ),
            }
        service = _knowledge_service(request.app)
        library = service.create_library(body.name, body.embedder_id, **kwargs)
        outcome, message = "completed", "Library created and embedder profile activated."
        response: dict[str, Any] = {"library": library}
        if context:
            embedder = service.store.get_embedder(str(service.active_embedder_id)) or {}
            response["activation"] = {
                "active": True,
                "library_id": str(service.active_library_id or library["id"]),
                "library_name": library.get("name"),
                "embedder_id": service.active_embedder_id,
                "embedder_name": embedder.get("model_name"),
                "model_path": service.embedder_path,
                "model_filename": Path(str(embedder.get("model_path") or "")).name,
                "database_path": str(service.vector_path),
                "embedding_dimension": service.embedder_dimension,
                "gpu_layers": service.embedder_gpu_layers,
            }
        return response
    except OperationCancelledError as exc:
        outcome, message = "completed", "Library creation/profile activation cancelled."
        raise HTTPException(status_code=409, detail="Embedder profile activation was cancelled.") from exc
    except KeyError as exc:
        message = str(exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        message = str(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        message = str(exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.post("/api/knowledge/libraries/{library_id}/assign-embedder")
def knowledge_assign_empty_library_embedder(
    library_id: str, body: KnowledgeLibraryEmbedderAssignmentRequest, request: Request,
) -> dict[str, Any]:
    """Claim the empty starter library for the first registered embedder.

    This is deliberately not a general reassignment API: a library containing
    themes/files or already assigned to a model cannot change embedder identity.
    """
    service = _knowledge_service(request.app)
    library = service.store.get_library(library_id)
    if library is None:
        raise HTTPException(status_code=404, detail="Library not found.")
    if not service.store.get_embedder(body.embedder_id):
        raise HTTPException(status_code=404, detail="Embedder registration not found.")
    if library.get("embedder_id"):
        if library["embedder_id"] == body.embedder_id:
            return {"library": library, "already_assigned": True}
        raise HTTPException(status_code=409, detail="A library's embedder assignment is immutable.")
    if int(library.get("document_count") or 0) or int(library.get("topic_count") or 0):
        raise HTTPException(
            status_code=409,
            detail="Only an empty, unassigned starter library can receive its first embedder. Create a new library instead.",
        )
    try:
        assigned = service.store.assign_library_embedder(library_id, body.embedder_id)
        return {"library": assigned, "already_assigned": False}
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/knowledge/libraries/{library_id}/activate")
def knowledge_activate_library(
    library_id: str, body: KnowledgeLibraryActivateRequest, request: Request,
) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.embedder.activate")
    outcome, message = "failed", "Embedder profile activation failed."
    try:
        _knowledge_operation_check(context)
        service = _knowledge_service(request.app)
        def publish_activation_progress(progress: dict[str, Any]) -> None:
            _knowledge_operation_progress(
                context, progress, phase=str(progress.get("stage") or "activating_embedder"),
                message=_embedder_lifecycle_progress_message(progress),
            )
        kwargs = {}
        if context:
            kwargs = {
                "operation_check": lambda: _knowledge_operation_check(context),
                "operation_commit": lambda action: _knowledge_operation_commit(
                    context, action, phase="committing_embedder_profile"
                ),
                "operation_progress": publish_activation_progress,
            }
        result = service.activate_library(library_id, body.n_gpu_layers, **kwargs)
        outcome, message = "completed", "Embedder profile activated and model is loaded."
        return result
    except OperationCancelledError as exc:
        outcome, message = "completed", "Embedder profile activation cancelled before commit."
        raise HTTPException(status_code=409, detail="Embedder profile activation was cancelled.") from exc
    except KeyError as exc:
        message = str(exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        message = str(exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbedderNativeLoadError as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.exception("Native embedder model construction failed for library %s", library_id)
        raise HTTPException(
            status_code=500,
            detail=f"Could not load the embedder for library '{library_id}': {exc}",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=409, detail=message) from exc
    except Exception as exc:
        # Native loader and CUDA errors are not limited to RuntimeError. Without
        # this branch FastAPI returned a generic 500 and the operation registry
        # retained only its generic initial message, which looked like a hang.
        message = f"{type(exc).__name__}: {exc}"
        logger.exception("Embedder profile activation failed for library %s", library_id)
        raise HTTPException(
            status_code=500,
            detail=f"Could not activate/load the embedder for library '{library_id}': {message}",
        ) from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.patch("/api/knowledge/libraries/{library_id}")
def knowledge_rename_library(library_id: str, body: KnowledgeRenameRequest, request: Request) -> dict[str, Any]:
    try:
        return {"library": _knowledge_service(request.app).store.rename_library(library_id, body.name)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/knowledge/libraries/{library_id}")
def knowledge_delete_library(library_id: str, request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).delete_library(library_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/knowledge/libraries/{library_id}/clear")
def knowledge_clear_library(library_id: str, request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).clear_library(library_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/knowledge/libraries/{library_id}/tree")
def knowledge_library_tree(library_id: str, request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).store.get_library_tree(library_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/knowledge/topics")
def knowledge_create_topic(body: KnowledgeTopicRequest, request: Request) -> dict[str, Any]:
    try:
        topic = _knowledge_service(request.app).store.create_topic(
            body.library_id, body.name, body.parent_topic_id
        )
        return {"topic": topic}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/api/knowledge/topics/{topic_id}")
def knowledge_rename_topic(topic_id: str, body: KnowledgeRenameRequest, request: Request) -> dict[str, Any]:
    try:
        return {"topic": _knowledge_service(request.app).store.rename_topic(topic_id, body.name)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/knowledge/topics")
def knowledge_delete_topics(
    body: KnowledgeTopicsDeleteRequest, request: Request,
) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).delete_topics(
            body.topic_ids, library_id=body.library_id
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/knowledge/topics/{topic_id}")
def knowledge_delete_topic(topic_id: str, request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).delete_topic(topic_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/knowledge/libraries/{library_id}/documents/{document_id}")
def knowledge_remove_document(
    library_id: str,
    document_id: str,
    request: Request,
    source_topic_id: str | None = None,
    remove_root_reference: bool = False,
) -> dict[str, Any]:
    """Remove a file placement; source files are never deleted from disk."""
    try:
        return _knowledge_service(request.app).remove_document_reference(
            document_id, library_id, source_topic_id, remove_root_reference
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/knowledge/topics/transfer")
def knowledge_transfer_topic(body: KnowledgeTopicTransferRequest, request: Request) -> dict[str, Any]:
    try:
        result = _knowledge_service(request.app).store.transfer_topic(
            body.item_id, body.target_parent_id, body.copy_item, body.insert_before_topic_id
        )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/knowledge/documents/transfer")
def knowledge_transfer_document(body: KnowledgeDocumentTransferRequest, request: Request) -> dict[str, Any]:
    try:
        _knowledge_service(request.app).store.transfer_document(
            body.document_id, body.library_id, body.target_topic_id,
            body.source_topic_id, body.copy_item, body.insert_before_document_id,
        )
        return {"operation": "copy" if body.copy_item else "move", "document_id": body.document_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
