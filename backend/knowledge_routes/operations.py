"""Embedder/model, maintenance, ingestion and retrieval endpoints."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..api_models.knowledge import (
    KnowledgeChatSettingsRequest, KnowledgeEmbedderRegisterRequest,
    KnowledgeEmbedderUnregisterRequest, KnowledgeGarbageCollectionRequest, KnowledgeIngestRequest,
    KnowledgeMaintenanceRequest, KnowledgeModelRequest, KnowledgeRefreshAllRequest,
)
from ..gpu_lifecycle import GPU_LIFECYCLE_LOCK
from ..knowledge_common import KNOWLEDGE_ROOT, KnowledgeDuplicateFilenameError, _stable_document_id
from ..session import get_session_store
from .common import (
    _finish_knowledge_operation, _knowledge_operation_check,
    _knowledge_operation_commit, _knowledge_operation_context,
    _knowledge_operation_progress, _knowledge_service,
    _embedder_lifecycle_progress_message,
)
from ..operations import OperationCancelledError, OperationNotFoundError

router = APIRouter()
logger = logging.getLogger(__name__)


def _embedder_registration_progress_message(progress: dict[str, Any]) -> str:
    """Build a readable registration status message from progress counters."""
    stage = str(progress.get("stage") or "registering")
    if stage == "metadata_start":
        return "Opening the GGUF header and validating its metadata…"
    if stage == "metadata":
        current = int(progress.get("metadata_fields_read") or 0)
        total = int(progress.get("metadata_fields_total") or 0)
        if total:
            return f"Reading GGUF header metadata… {current:,} / {total:,} fields"
        return "Reading GGUF header metadata…"
    return "Registering embedding model…"



@router.get("/api/knowledge/embedders")
def knowledge_list_embedders(request: Request) -> dict[str, Any]:
    service = _knowledge_service(request.app)
    return {"embedders": service.list_embedders() if service.registry_enabled else []}


@router.post("/api/knowledge/embedders/register")
def knowledge_register_embedder(
    body: KnowledgeEmbedderRegisterRequest, request: Request,
) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.embedder.register")
    outcome, message = "failed", "Embedder registration failed."

    def publish_registration_progress(progress: dict[str, Any]) -> None:
        _knowledge_operation_progress(
            context,
            progress,
            phase=str(progress.get("stage") or "registering_embedder"),
            message=_embedder_registration_progress_message(progress),
        )

    try:
        _knowledge_operation_check(context)
        service = _knowledge_service(request.app)
        register_kwargs = {}
        if context:
            register_kwargs = {
                "operation_check": lambda: _knowledge_operation_check(context),
                "operation_commit": lambda action: _knowledge_operation_commit(
                    context, action, phase="saving_registration"
                ),
                "operation_progress": publish_registration_progress,
            }
        result = service.register_embedder(
            body.model_path, body.embedding_config, **register_kwargs
        )
        outcome = "completed"
        message = "Embedder registered by 100 KiB SHA-256 fingerprint, file size and embedding configuration."
        return {"embedder": result, "warning": None}
    except OperationCancelledError as exc:
        outcome, message = "completed", "Embedder registration cancelled."
        raise HTTPException(status_code=409, detail="Embedder registration was cancelled.") from exc
    except (FileNotFoundError, ValueError) as exc:
        message = str(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.exception("Embedder registration failed for path %s", body.model_path)
        raise HTTPException(status_code=500, detail=f"Could not register embedder: {message}") from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.get("/api/knowledge/embedders/{embedder_id}/usage")
def knowledge_embedder_unregistration_preview(embedder_id: str, request: Request) -> dict[str, Any]:
    """Return the destructive deletion scope before the user confirms it."""
    try:
        return _knowledge_service(request.app).embedder_unregistration_preview(embedder_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/knowledge/embedders/{embedder_id}/unregister")
def knowledge_unregister_embedder(
    embedder_id: str, body: KnowledgeEmbedderUnregisterRequest, request: Request,
) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.embedder.unregister")
    outcome, message = "failed", "Embedder unregister failed."
    try:
        _knowledge_operation_check(context)
        kwargs = {"confirm": body.confirm, "confirmation_token": body.confirmation_token}
        if context:
            kwargs.update({
                "operation_check": lambda: _knowledge_operation_check(context),
                "operation_commit": lambda action: _knowledge_operation_commit(
                    context, action, phase="deleting_embedder_database",
                ),
            })
        result = _knowledge_service(request.app).unregister_embedder(embedder_id, **kwargs)
        outcome, message = "completed", "Embedder and its database were deleted."
        return result
    except OperationCancelledError as exc:
        outcome, message = "completed", "Embedder unregister cancelled before destructive cleanup."
        raise HTTPException(status_code=409, detail="Embedder unregister was cancelled.") from exc
    except KeyError as exc:
        message = str(exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (PermissionError, ValueError, RuntimeError) as exc:
        message = str(exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=500, detail=f"Could not unregister embedder: {message}") from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.post("/api/knowledge/models/embedder/load")
def knowledge_load_embedder(body: KnowledgeModelRequest, request: Request) -> dict[str, Any]:
    application = request.app
    context = _knowledge_operation_context(request, "knowledge.embedder.load")
    outcome, message = "failed", "Embedder load failed."
    try:
        _knowledge_operation_check(context)
        service = _knowledge_service(application)
        def publish_load_progress(progress: dict[str, Any]) -> None:
            _knowledge_operation_progress(
                context, progress, phase=str(progress.get("stage") or "loading_embedder"),
                message=_embedder_lifecycle_progress_message(progress),
            )
        publish_load_progress({"stage": "waiting_for_lifecycle_locks"})
        # Keep the service's lock order: library switch before the GPU lock.
        with getattr(service, "library_switch_lock", nullcontext()), GPU_LIFECYCLE_LOCK:
            _knowledge_operation_check(context)
            publish_load_progress({"stage": "lifecycle_locks_acquired"})
            if getattr(application.state, "load_status", "unloaded") in {"loading", "unloading"}:
                raise HTTPException(status_code=409, detail="Wait for the Qwen model lifecycle operation to finish.")
            load_kwargs = {"requested_gpu_layers": body.n_gpu_layers}
            if context:
                load_kwargs["operation_progress"] = publish_load_progress
            if body.embedding_config is not None:
                load_kwargs["embedding_config"] = body.embedding_config
            if context:
                load_kwargs.update({
                    "operation_check": lambda: _knowledge_operation_check(context),
                    "operation_commit": lambda action: _knowledge_operation_commit(
                        context, action, phase="publishing_embedder"
                    ),
                })
            result = service.load_embedder(body.model_path, body.n_gpu_layers, **load_kwargs)
        outcome, message = "completed", "Embedder loaded."
        return result
    except OperationCancelledError as exc:
        outcome, message = "completed", "Embedder load cancelled; unpublished model released."
        raise HTTPException(status_code=409, detail="Embedder load was cancelled.") from exc
    except HTTPException as exc:
        message = str(exc.detail)
        raise
    except (FileNotFoundError, ValueError) as exc:
        message = str(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.exception("Embedder load failed")
        raise HTTPException(status_code=500, detail=f"Could not load embedder: {message}") from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.post("/api/knowledge/models/embedder/unload")
def knowledge_unload_embedder(request: Request) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.embedder.unload")
    outcome, message = "failed", "Embedder unload failed."
    try:
        _knowledge_operation_check(context)
        with GPU_LIFECYCLE_LOCK:
            _knowledge_operation_check(context)
            if getattr(request.app.state, "load_status", "unloaded") in {"loading", "unloading"}:
                raise HTTPException(status_code=409, detail="Wait for the Qwen model lifecycle operation to finish.")
            service = _knowledge_service(request.app)
            kwargs = {}
            if context:
                kwargs = {
                    "operation_check": lambda: _knowledge_operation_check(context),
                    "operation_commit": lambda action: _knowledge_operation_commit(
                        context, action, phase="unloading_embedder",
                    ),
                }
            service.unload_embedder(**kwargs)
        outcome, message = "completed", "Embedder unloaded."
        return {"loaded": False}
    except OperationCancelledError as exc:
        outcome, message = "completed", "Embedder unload cancelled before native cleanup."
        raise HTTPException(status_code=409, detail="Embedder unload was cancelled.") from exc
    except HTTPException as exc:
        message = str(exc.detail)
        raise
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=500, detail=f"Could not unload embedder: {message}") from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.post("/api/knowledge/models/reranker/load")
def knowledge_load_reranker(body: KnowledgeModelRequest, request: Request) -> dict[str, Any]:
    application = request.app
    context = _knowledge_operation_context(request, "knowledge.reranker.load")
    outcome, message = "failed", "Reranker load failed."
    try:
        _knowledge_operation_check(context)
        with GPU_LIFECYCLE_LOCK:
            _knowledge_operation_check(context)
            if getattr(application.state, "load_status", "unloaded") in {"loading", "unloading"}:
                raise HTTPException(status_code=409, detail="Wait for the Qwen model lifecycle operation to finish.")
            kwargs = {"requested_gpu_layers": body.n_gpu_layers}
            if context:
                kwargs.update({
                    "operation_check": lambda: _knowledge_operation_check(context),
                    "operation_commit": lambda action: _knowledge_operation_commit(
                        context, action, phase="publishing_reranker"
                    ),
                })
            result = _knowledge_service(application).load_reranker(
                body.model_path, body.n_gpu_layers, **kwargs
            )
        outcome, message = "completed", "Reranker loaded."
        return result
    except OperationCancelledError as exc:
        outcome, message = "completed", "Reranker load cancelled; unpublished model released."
        raise HTTPException(status_code=409, detail="Reranker load was cancelled.") from exc
    except HTTPException as exc:
        message = str(exc.detail)
        raise
    except (FileNotFoundError, ValueError) as exc:
        message = str(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=500, detail=f"Could not load BGE reranker: {message}") from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.post("/api/knowledge/models/reranker/unload")
def knowledge_unload_reranker(request: Request) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.reranker.unload")
    outcome, message = "failed", "Reranker unload failed."
    try:
        _knowledge_operation_check(context)
        with GPU_LIFECYCLE_LOCK:
            _knowledge_operation_check(context)
            if getattr(request.app.state, "load_status", "unloaded") in {"loading", "unloading"}:
                raise HTTPException(status_code=409, detail="Wait for the Qwen model lifecycle operation to finish.")
            kwargs = {}
            if context:
                kwargs = {
                    "operation_check": lambda: _knowledge_operation_check(context),
                    "operation_commit": lambda action: _knowledge_operation_commit(
                        context, action, phase="unloading_reranker"
                    ),
                }
            _knowledge_service(request.app).unload_reranker(**kwargs)
        outcome, message = "completed", "Reranker unloaded."
        return {"loaded": False}
    except OperationCancelledError as exc:
        outcome, message = "completed", "Reranker unload cancelled before native cleanup."
        raise HTTPException(status_code=409, detail="Reranker unload was cancelled.") from exc
    except HTTPException as exc:
        message = str(exc.detail)
        raise
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        raise HTTPException(status_code=500, detail=f"Could not unload reranker: {message}") from exc
    finally:
        _finish_knowledge_operation(context, outcome=outcome, message=message)


@router.post("/api/knowledge/garbage-collect")
def knowledge_garbage_collect(
    body: KnowledgeGarbageCollectionRequest, request: Request
) -> dict[str, Any]:
    service = _knowledge_service(request.app)
    session_store = get_session_store(request.app)
    result = service.garbage_collect(session_store.chat_ids(), dry_run=not body.confirm)
    result["orphan_conversation_files"] = session_store.garbage_collect_orphan_conversation_files(
        dry_run=not body.confirm
    )
    result["orphan_conversation_file_count"] = len(result["orphan_conversation_files"])
    result["message"] = (
        "Preview only. Confirm to remove these orphaned metadata records, vectors, and chat files."
        if not body.confirm else
        "Garbage collection completed. Original PDF/TXT source files were left untouched."
    )
    return result


@router.post("/api/knowledge/maintenance")
def knowledge_vector_maintenance(
    body: KnowledgeMaintenanceRequest, request: Request
) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).maintain_vectors(
            rebuild_index=body.rebuild_index,
            cleanup_older_than_days=body.cleanup_older_than_days,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"LanceDB maintenance failed: {type(exc).__name__}: {exc}"
        ) from exc


@router.post("/api/knowledge/ingest")
def knowledge_ingest(body: KnowledgeIngestRequest, request: Request) -> dict[str, Any]:
    context = _knowledge_operation_context(request, "knowledge.ingestion")
    try:
        _knowledge_operation_check(context)
        job_id = _knowledge_service(request.app).start_ingestion(
            body.paths, body.library_id, body.topic_id, body.mode, body.exclude_paths,
            body.parser_config, body.chunk_size, body.chunk_overlap,
            operation_context=context,
        )
    except KnowledgeDuplicateFilenameError as exc:
        _finish_knowledge_operation(context, outcome="failed", message=str(exc))
        service = _knowledge_service(request.app)
        import_root = (KNOWLEDGE_ROOT / "imports").resolve()
        conflicts = []
        for item in exc.conflicts:
            conflict = dict(item)
            existing_path = Path(str(conflict.get("existing_path") or "")).expanduser().resolve()
            try:
                existing_path.relative_to(import_root)
                managed_import = True
            except ValueError:
                managed_import = False
            conflict["overwrite_allowed"] = bool(
                managed_import and existing_path.is_file()
                and service.store.get_document(_stable_document_id(str(existing_path)))
            )
            conflicts.append(conflict)
        raise HTTPException(status_code=409, detail={
            "code": "duplicate_filename",
            "message": str(exc),
            "conflicts": conflicts,
        }) from exc
    except OperationCancelledError as exc:
        _finish_knowledge_operation(context, outcome="completed", message="Ingestion cancelled before queueing.")
        raise HTTPException(status_code=409, detail="Ingestion was cancelled before queueing.") from exc
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        _finish_knowledge_operation(context, outcome="failed", message=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _finish_knowledge_operation(
            context, outcome="failed", message=f"{type(exc).__name__}: {exc}"
        )
        raise HTTPException(status_code=500, detail=f"Could not queue ingestion: {type(exc).__name__}: {exc}") from exc
    return {"job_id": job_id, "status": "queued", "mode": body.mode}




@router.post("/api/knowledge/libraries/{library_id}/refresh-all")
def knowledge_refresh_all_documents(
    library_id: str, body: KnowledgeRefreshAllRequest, request: Request,
) -> dict[str, Any]:
    """Queue a full rebuild for the selected library's assigned embedder."""
    context = _knowledge_operation_context(request, "knowledge.ingestion")
    try:
        _knowledge_operation_check(context)
        job_id = _knowledge_service(request.app).start_refresh_all_documents(
            library_id, body.parser_config, operation_context=context,
        )
    except OperationCancelledError as exc:
        _finish_knowledge_operation(
            context, outcome="completed", message="Refresh cancelled before queueing."
        )
        raise HTTPException(status_code=409, detail="Refresh was cancelled before queueing.") from exc
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        _finish_knowledge_operation(context, outcome="failed", message=str(exc))
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        _finish_knowledge_operation(
            context, outcome="failed", message=f"{type(exc).__name__}: {exc}"
        )
        logger.exception("Could not queue full document refresh for library %s", library_id)
        raise HTTPException(
            status_code=500, detail=f"Could not queue Refresh all documents: {type(exc).__name__}: {exc}"
        ) from exc
    return {"job_id": job_id, "status": "queued", "mode": "refresh_all"}


@router.post("/api/knowledge/jobs/{job_id}/cancel")
def knowledge_cancel_job(job_id: str, request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).cancel_ingestion(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/knowledge/retrieval/{retrieval_id}")
def knowledge_retrieval(retrieval_id: str, request: Request) -> dict[str, Any]:
    result = _knowledge_service(request.app).store.get_retrieval(retrieval_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Retrieval record not found.")
    return result


@router.get("/api/knowledge/jobs/{job_id}")
def knowledge_job(job_id: str, request: Request) -> dict[str, Any]:
    result = _knowledge_service(request.app).store.get_job(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Indexing job not found.")
    return result


@router.get("/api/knowledge/jobs/by-operation/{operation_id}")
def knowledge_job_by_operation(operation_id: str, request: Request) -> dict[str, Any]:
    """Recover an ingestion job when the initial queue response was lost."""
    registry = getattr(request.app.state, "operation_registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Operation tracking is unavailable.")
    try:
        operation = registry.get(operation_id)
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Ingestion operation not found.") from exc
    if operation.kind != "knowledge.ingestion":
        raise HTTPException(status_code=409, detail="Operation is not an ingestion job.")
    result = _knowledge_service(request.app).get_ingestion_job_for_operation(operation_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Ingestion job has not been queued yet.")
    return result


@router.get("/api/knowledge/chat/{chat_id}")
def knowledge_get_chat_settings(chat_id: str, request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).get_chat_settings(chat_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        # A saved chat can reference a library whose embedder registration was
        # removed. This is a recoverable configuration conflict, not a server
        # failure: the UI can display the actual reason and let the user repair it.
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.put("/api/knowledge/chat/{chat_id}")
def knowledge_save_chat_settings(chat_id: str, body: KnowledgeChatSettingsRequest,
                                 request: Request) -> dict[str, Any]:
    try:
        return _knowledge_service(request.app).save_chat_settings(
            chat_id, body.model_dump()
        )
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
