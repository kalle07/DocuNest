"""FastAPI application exposing the local GGUF model to the browser UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hmac
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
# Compatibility re-exports keep existing server.* request-model imports working.
from .api_models import (
    ChatRequest, QuerySuggestionsRequest, SystemPromptRequest,
    OpenAIChatCompletionRequest, OpenAICompletionRequest, ModelAnalyzeRequest,
    ModelRuntimeSettings, ModelLoadRequest, SessionRequest, ThinkRequest,
    MessageMutationRequest, ChatCreateRequest, FolderCreateRequest,
    ChatRenameRequest, FolderRenameRequest, LibraryTransferRequest,
    KnowledgeModelRequest, KnowledgeGarbageCollectionRequest,
    KnowledgeMaintenanceRequest, KnowledgeIngestRequest, KnowledgeScanRequest,
    KnowledgeImportRequest, KnowledgeImportResolveRequest,
    KnowledgeLocalImportRequest, KnowledgeHelperImportAckRequest,
    KnowledgeLibraryRequest, KnowledgeTopicRequest, KnowledgeRenameRequest, KnowledgeTopicsDeleteRequest,
    KnowledgeTopicTransferRequest, KnowledgeDocumentTransferRequest,
    KnowledgeChatSettingsRequest,
    OperationStartRequest, OperationFinishRequest,
)
# Re-export endpoint callables for integrations that previously imported server.*.
from .knowledge_routes import (
    router as knowledge_router, _knowledge_service, _native_knowledge_dialog,
    knowledge_status, knowledge_scan, knowledge_browse, knowledge_list_libraries,
    knowledge_import_paths, knowledge_import_local_paths,
    knowledge_helper_import_pending, knowledge_helper_import_ack,
    knowledge_upload, knowledge_resolve_import, knowledge_cancel_import,
    knowledge_create_library, knowledge_rename_library, knowledge_delete_library,
    knowledge_library_tree, knowledge_create_topic, knowledge_rename_topic,
    knowledge_delete_topic, knowledge_delete_topics, knowledge_remove_document, knowledge_transfer_topic,
    knowledge_transfer_document, knowledge_load_embedder, knowledge_unload_embedder,
    knowledge_load_reranker, knowledge_unload_reranker, knowledge_garbage_collect,
    knowledge_vector_maintenance, knowledge_ingest, knowledge_cancel_job,
    knowledge_retrieval, knowledge_job, knowledge_get_chat_settings,
    knowledge_save_chat_settings,
)

from .chat.templates import build_effective_system_prompt
from .chat.tokenization import (
    build_reasoning_options, count_tokens, count_chat_prompt_tokens, fit_generation_tokens,
)
from .chat.formatting import (
    content_to_text, iter_chat_stream, iter_chat_stream_events, response_mapping, strip_stream_markers, strip_think_markers,
)
from .config import (
    MAX_TOKENS,
    STREAM_SEND_EVERY_N_CHUNKS,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    MIN_P,
    REPEAT_PENALTY,
    FREQUENCY_PENALTY,
    PRESENCE_PENALTY,
    ENABLE_THINKING,
)
from .gpu_lifecycle import GPU_LIFECYCLE_LOCK
from .model_runtime import (
    generation_lock,
    _ensure_generation_runtime,
    _current_context_size,
    _clear_active_generation,
    _load_model_in_background,
    _start_model_load,
    _unload_model_in_background,
    _restore_knowledge_models_on_startup,
)
from .model_routes import (
    router as model_router,
    _open_gguf_file_dialog,
    _validate_selected_model_path,
    status,
    browse_model_endpoint,
    analyze_model_endpoint,
    _recalculate_placement_for_selected_context,
    load_model_endpoint,
    unload_model_endpoint,
)

# Phase 7 Step 2 route modules. Re-exports preserve legacy server.* imports.
from .openai_routes import (
    router as openai_router, _is_native_context_limit_error, _openai_error,
    _authorize_openai_request, _json_compatible, _openai_model_id,
    _openai_model_or_error, _normalize_openai_messages,
    _acquire_openai_generation, _finish_openai_generation, _openai_usage,
    _openai_chat_kwargs, _openai_chunk, _stream_openai_chat,
    openai_list_models, openai_retrieve_model, openai_chat_completions,
    openai_text_completions,
)
from .settings_routes import (
    router as settings_router, _apply_system_prompt, set_thinking,
    _chat_includes_documents, _system_prompt_lock, _discard_session_system_prompts,
    _get_session_system_prompt, get_system_prompt, reset_system_prompt,
    update_system_prompt, reset_session,
)
from .chat_routes import (
    router as chat_router, _sse, _command_response, _message_storage_index,
    _format_turn_retrieval_context, _build_generation_messages, _find_user_turn,
    _clear_turn_retrieval_metadata, _create_generation_response, stop_generation,
    send_message_from_history, generate_chat_query_suggestions, chat,
)
from .chat_attachment_routes import router as chat_attachment_router
from .session_routes import (
    router as session_router, list_chats, create_chat, rename_chat, delete_chat,
    create_folder, rename_folder, delete_folder, transfer_library_item, history,
    edit_message, delete_message,
)

from .session import SessionStore
from .chat_attachments import cleanup_orphan_chat_attachments
from .storage.paths import APP_DATA_DIR
from .knowledge import KnowledgeService
from .operations import OperationRegistry
from .local_import_helper import ensure_import_helper_token, helper_state_root
from .operation_routes import router as operation_router

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
STATIC_DIR = FRONTEND_DIR / "static"

sessions = SessionStore()
# LibraryTransferRequest retains copy_item: bool = False in api_models.session.

def _restore_startup_models_with_readiness(
    application: FastAPI, knowledge_service: object,
) -> dict[str, dict[str, object]]:
    """Restore the chat, embedder and reranker models, publishing terminal readiness."""
    application.state.startup_model_restore_status = {
        "status": "loading",
        "message": "Loading the configured chat, embedder and reranker models…",
        "models": {},
    }
    try:
        knowledge_status = _restore_knowledge_models_on_startup(application, knowledge_service)
        model_status: dict[str, dict[str, object]] = {
            "chat": dict(getattr(application.state, "default_chat_model_restore_status", {}) or {})
        }
        model_status.update({
            str(key): dict(value)
            for key, value in (knowledge_status or {}).items()
            if isinstance(value, dict)
        })
        application.state.startup_model_restore_status = {
            "status": "completed",
            "message": "Initial model restoration reached a terminal state.",
            "models": model_status,
        }
        return knowledge_status
    except Exception as exc:
        logging.getLogger(__name__).exception("Initial model restoration failed.")
        knowledge_model_status = getattr(knowledge_service, "startup_model_status", {}) or {}
        model_status = {
            "chat": dict(getattr(application.state, "default_chat_model_restore_status", {}) or {})
        }
        model_status.update({
            str(key): dict(value)
            for key, value in knowledge_model_status.items()
            if isinstance(value, dict)
        })
        application.state.startup_model_restore_status = {
            "status": "failed",
            "message": f"{type(exc).__name__}: {exc}",
            "models": model_status,
        }
        # Readiness is still terminal: the UI can start the optional inbox and
        # surface model-specific errors separately instead of waiting forever.
        return {}
    finally:
        finished = getattr(application.state, "startup_model_restore_finished", None)
        if finished is not None:
            finished.set()


def _request_shutdown_cancellation(application: FastAPI) -> list[dict[str, object]]:
    """Signal active operations before application teardown waits on workers.

    The registry forwards cancellation to operation-owned worker events.
    Irreversible native cleanup operations are deliberately left running.
    """
    registry = getattr(application.state, "operation_registry", None)
    if registry is None:
        return []
    return registry.request_cancel_active()


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Start HTTP immediately; initialize the GGUF model in the background."""
    application.state.model = None
    application.state.model_path = None
    application.state.requested_model_path = None
    application.state.model_metadata = None
    application.state.model_load_report = None
    application.state.runtime_settings = None
    application.state.requested_runtime_settings = None
    application.state.requested_model_info = None
    application.state.last_loaded_model_path = None
    application.state.last_loaded_runtime_settings = None
    application.state.last_loaded_model_info = None
    application.state.chat_model_reload_lock = threading.RLock()
    application.state.bulk_model_unload_lock = threading.Lock()
    # Serializes the one-time startup restore with a later restore requested
    # after Tkinter finishes downloading first-run models.
    application.state.default_model_restore_lock = threading.Lock()
    application.state.default_chat_model_restore_status = {
        "status": "pending", "message": "Default chat model initialization has not run yet."
    }
    application.state.gguf_analysis_cache = {}
    application.state.mtp_runtime_history = {}
    application.state.chat_template_parameters = set()
    application.state.system_prompt = ""
    application.state.system_prompt_template = ""
    application.state.system_prompt_sessions = {}
    application.state.system_prompt_revision = 0
    application.state.system_prompt_lock = threading.RLock()
    helper_token_path = ensure_import_helper_token(helper_state_root())
    print(f"Local file-manager import helper token ready: {helper_token_path}")
    application.state.knowledge = KnowledgeService()
    knowledge = application.state.knowledge
    removed_attachment_dirs = cleanup_orphan_chat_attachments(set(sessions.chat_ids()))
    if removed_attachment_dirs:
        print(
            "Removed stale or orphaned temporary chat attachment data for "
            f"{len(removed_attachment_dirs)} deleted chat(s)."
        )
    bind_session_store = getattr(knowledge, "bind_session_store", None)
    if callable(bind_session_store):
        bind_session_store(sessions)
    print(f"Application data directory: {APP_DATA_DIR}")
    print(f"Knowledge metadata database loaded: {knowledge.store.path}")
    if knowledge._vector_db_loaded_at_startup:
        print(f"Knowledge vector database loaded: {knowledge.vector_path}")
    else:
        print(f"Knowledge vector database not present yet: {knowledge.vector_path}")
    application.state.load_status = "unloaded"
    application.state.load_error = None
    application.state.load_phase = "idle"
    application.state.load_operation_id = None
    application.state.load_elapsed_seconds = 0.0
    application.state.load_started_at = time.perf_counter()
    application.state.load_finished = threading.Event()
    application.state.load_finished.set()
    application.state.lifecycle_lock = threading.RLock()
    _ensure_generation_runtime(application)
    # Restore knowledge models at their last explicitly selected placement.
    # No automatic CPU fallback or device migration is performed. The event
    # becomes terminal even when one or more configured models are unavailable.
    application.state.startup_model_restore_finished = threading.Event()
    application.state.startup_model_restore_status = {
        "status": "pending",
        "message": "Waiting for initial model restoration.",
        "models": {},
    }
    application.state.knowledge_model_startup_thread = threading.Thread(
        target=_restore_startup_models_with_readiness,
        args=(application, knowledge),
        name="knowledge-model-startup",
        daemon=True,
    )
    application.state.knowledge_model_startup_thread.start()

    print(
        "Browser server is available. InvenLens automatically loads the built-in "
        "LFM3, BGE-M3 and BGE reranker GGUF files when their expected filenames "
        "are present in the per-user model folders."
    )
    print("Use Open GGUF to select a different chat model when needed.")
    try:
        yield
    finally:
        cleanup_errors: list[str] = []

        # Stop cancellable operations before waiting on native construction,
        # generation, ingestion, or GPU lifecycle locks. Native constructors
        # and destructors are allowed to reach their safe completion boundary.
        try:
            cancelled = _request_shutdown_cancellation(application)
            if cancelled:
                print(f"Shutdown requested cancellation for {len(cancelled)} active operation(s).")
        except Exception as exc:
            message = f"Could not cancel active operations: {type(exc).__name__}: {exc}"
            cleanup_errors.append(message)
            print(f"SHUTDOWN WARNING: {message}")

        # A native model constructor cannot be interrupted safely. Wait for it
        # to finish; a pending cancellation makes its worker close the model
        # instead of publishing it as the active chat model.
        try:
            application.state.load_finished.wait()
        except Exception as exc:
            message = f"Could not wait for the chat-model loader: {type(exc).__name__}: {exc}"
            cleanup_errors.append(message)
            print(f"SHUTDOWN WARNING: {message}")

        knowledge_startup_thread = getattr(
            application.state, "knowledge_model_startup_thread", None
        )
        if knowledge_startup_thread is not None and knowledge_startup_thread.is_alive():
            try:
                knowledge_startup_thread.join()
            except Exception as exc:
                message = f"Could not join Knowledge startup worker: {type(exc).__name__}: {exc}"
                cleanup_errors.append(message)
                print(f"SHUTDOWN WARNING: {message}")

        # Serialize against chat generation and model replacement. Knowledge
        # cleanup has its own lifecycle locks and independently attempts to
        # unload the reranker, embedder and vector database.
        generation_lock.acquire()
        try:
            knowledge = getattr(application.state, "knowledge", None)
            if knowledge is not None:
                try:
                    knowledge.close()
                    print("Knowledge models and vector database closed.")
                except Exception as exc:
                    message = f"Knowledge cleanup: {type(exc).__name__}: {exc}"
                    cleanup_errors.append(message)
                    print(f"SHUTDOWN WARNING: {message}")

            # Close both the active chat model and any unpublished model left
            # by a failed/cancelled load. Serialize native destruction with
            # all other llama.cpp model allocation and release operations.
            model_attributes = (
                ("model", "chat model"),
                ("unpublished_model", "unpublished chat model"),
            )
            closed_resource_ids: set[int] = set()
            with GPU_LIFECYCLE_LOCK:
                for attribute, label in model_attributes:
                    model = getattr(application.state, attribute, None)
                    if model is None or id(model) in closed_resource_ids:
                        continue
                    closed_resource_ids.add(id(model))
                    try:
                        close = getattr(model, "close", None)
                        if callable(close):
                            close()
                    except Exception as exc:
                        message = f"{label} cleanup: {type(exc).__name__}: {exc}"
                        cleanup_errors.append(message)
                        print(f"SHUTDOWN WARNING: {message}")
                    else:
                        # Clear all aliases only after close returned normally.
                        for candidate, _candidate_label in model_attributes:
                            if getattr(application.state, candidate, None) is model:
                                setattr(application.state, candidate, None)
                        print(f"{label.capitalize()} unloaded.")
        finally:
            generation_lock.release()

        if cleanup_errors:
            print(
                "\nInvenLens shutdown finished with cleanup warning(s). "
                "See the runtime log for details."
            )
        else:
            print("\nInvenLens shutdown complete. All loaded models were unloaded.")

app = FastAPI(
    title="Local GGUF Chat",
    description=(
        "Local browser interface and OpenAI-compatible API for the one "
        "currently loaded llama-cpp-python GGUF model."
    ),
    lifespan=lifespan,
)
app.state.sessions = sessions
app.state.operation_registry = OperationRegistry()
# Runtime providers point to the single application-owned services.
app.state.session_store_provider = lambda: sessions
app.state.model_status_helpers = {
    "chat_includes_documents": _chat_includes_documents,
    "get_session_system_prompt": _get_session_system_prompt,
    "build_generation_messages": _build_generation_messages,
}
app.include_router(knowledge_router)
app.include_router(operation_router)
@app.middleware("http")
async def protect_remote_management_api(request: Request, call_next):
    """Keep management APIs local-only unless a remote caller supplies a bearer key."""
    if request.method == "OPTIONS" or not request.url.path.startswith("/api/"):
        return await call_next(request)
    client_host = request.client.host if request.client else ""
    is_loopback = client_host in {"127.0.0.1", "::1", "localhost", "testclient"}
    if is_loopback:
        return await call_next(request)
    configured_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not configured_key:
        return JSONResponse(
            status_code=403,
            content={"detail": "Management API is restricted to localhost unless OPENAI_API_KEY is configured."},
        )
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token, configured_key):
        return JSONResponse(
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
            content={"detail": "A valid Bearer API key is required."},
        )
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Keep request-validation failures in the OpenAI error envelope on /v1."""
    if request.url.path.startswith("/v1/"):
        errors = exc.errors()
        first = errors[0] if errors else {}
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        message = first.get("msg", "Invalid request.")
        return _openai_error(
            f"{location}: {message}" if location else str(message),
            status_code=400,
            error_type="invalid_request_error",
            code="validation_error",
        )
    from fastapi.exception_handlers import request_validation_exception_handler
    return await request_validation_exception_handler(request, exc)

app.include_router(openai_router)

@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the chat interface without allowing stale HTML to be cached."""
    return FileResponse(
        FRONTEND_DIR / "index.html",
        headers={"Cache-Control": "no-store, max-age=0"},
    )

app.include_router(model_router)
app.include_router(settings_router)
app.include_router(chat_router)
app.include_router(session_router)
app.include_router(chat_attachment_router)
