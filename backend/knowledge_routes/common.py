"""Shared helpers used by Knowledge API route groups."""

from fastapi import FastAPI

from ..knowledge_service import KnowledgeService


def _knowledge_service(application: FastAPI) -> KnowledgeService:
    service = getattr(application.state, "knowledge", None)
    if service is None:
        service = KnowledgeService()
        application.state.knowledge = service
    return service


def _knowledge_operation_context(request, expected_kind: str):
    """Claim one Knowledge model operation request from its operation ID header."""
    from fastapi import HTTPException

    from ..operations import OperationNotFoundError, OperationRegistry

    operation_id = request.headers.get("X-Operation-ID")
    if not operation_id:
        return None
    registry = getattr(request.app.state, "operation_registry", None)
    if not isinstance(registry, OperationRegistry):
        raise HTTPException(status_code=503, detail="Operation tracking is unavailable.")
    try:
        operation = registry.get(operation_id)
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Knowledge operation not found.") from exc
    if operation.kind != expected_kind:
        raise HTTPException(status_code=409, detail="Operation type does not match this Knowledge request.")
    if operation.terminal:
        raise HTTPException(status_code=409, detail=f"Knowledge operation is already {operation.status}.")
    if not registry.claim_phase(
        operation_id, ("starting",), f"{expected_kind.rsplit('.', 1)[-1]}_working",
        message="Knowledge operation is running.",
    ):
        # Stop may arrive after the browser's running handshake but before the
        # route gets scheduled. In that case this request owns the safe terminal
        # transition even though no native worker has started.
        registry.finish(operation_id, outcome="completed", message="Stopped before Knowledge work began.")
        raise HTTPException(status_code=409, detail="Knowledge operation was cancelled before it started.")
    return registry, operation_id


def _knowledge_operation_check(context) -> None:
    """Raise when the request's operation has received a Stop request."""
    if context is None:
        return
    from ..operations import OperationCancelledError

    registry, operation_id = context
    try:
        registry.raise_if_cancelled(operation_id)
    except OperationCancelledError:
        raise


def _knowledge_operation_commit(context, action, *, phase: str = "committing") -> bool:
    """Disable Stop at the short atomic model/profile publication boundary."""
    if context is None:
        action()
        return True
    registry, operation_id = context
    if not registry.set_cancellable(
        operation_id, False, phase=phase,
        message="Finishing Knowledge model/profile commit; Stop is no longer available.",
    ):
        return False
    action()
    return True


def _embedder_lifecycle_progress_message(progress: dict) -> str:
    """Format the current embedder activation/load phase for the UI."""
    stage = str(progress.get("stage") or "loading")
    messages = {
        "waiting_for_lifecycle_locks": "Waiting for the Knowledge/GPU lifecycle locks…",
        "lifecycle_locks_acquired": "Lifecycle locks acquired; checking the selected library…",
        "registered_profile_found": f"Registered embedder found: {progress.get('embedder_name') or 'model'}.",
        "verifying_registered_file": "Verifying the registered GGUF file and its SHA-256…",
        "waiting_for_model_locks": "Waiting for model runtime locks before loading…",
        "model_locks_acquired": "Model runtime locks acquired; preparing the embedding runtime…",
        "closing_previous_model": "Closing the previously loaded embedder safely…",
        "native_constructor_start": str(progress.get("message") or "Starting llama-cpp-python embedding model construction…"),
        "native_constructor_complete": "Native embedding model construction completed; publishing the model…",
        "publishing_model": "Publishing the loaded embedder and runtime settings…",
        "switching_vector_database": "Switching to this embedder's isolated vector database…",
        "profile_activated": "Embedder loaded and Knowledge profile activated.",
        "model_loaded": "Embedder loaded successfully.",
    }
    if stage in {"sha256", "sha256_cached"}:
        total = max(0, int(progress.get("total_bytes") or 0))
        current = max(0, int(progress.get("bytes_processed") or 0))
        percent = float(progress.get("percent") or 0)
        if stage == "sha256_cached" or progress.get("cached"):
            return "SHA-256 verified using the cached file fingerprint."
        return f"Verifying GGUF SHA-256… {percent:.1f}% ({current:,} / {total:,} bytes)"
    return messages.get(stage, f"Embedder activation stage: {stage.replace('_', ' ')}…")


def _knowledge_operation_progress(context, progress: dict, *, phase: str, message: str) -> None:
    """Publish progress from an active Knowledge operation, when tracked."""
    if context is None:
        return
    registry, operation_id = context
    registry.set_progress(operation_id, progress, phase=phase, message=message)


def _finish_knowledge_operation(context, *, outcome: str = "completed", message: str = "") -> None:
    """Finalize operation-owned Knowledge work after its request has settled."""
    if context is None:
        return
    from ..operations import OperationNotFoundError

    registry, operation_id = context
    try:
        registry.finish(operation_id, outcome=outcome, message=message)
    except OperationNotFoundError:
        return
