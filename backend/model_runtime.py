"""Shared GGUF model lifecycle and generation runtime coordination."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from .chat.templates import (
    extract_system_prompt_from_template, validate_embedded_chat_template,
)
from .config import LAZY_MODE, validate_config
from .model_load_profiles import CHAT_LOAD_MODE_NAME
from .gpu_lifecycle import GPU_LIFECYCLE_LOCK
from .interrupts import install_abort_callback
from .model.loader import (
    SpeculativeMTPInitializationError, build_model_kwargs, load_model_with_optional_mtp,
)
from .model.mtp_runtime import record_mtp_runtime_result
from .operations import OperationCancelledError, OperationRegistry

LOGGER = logging.getLogger(__name__)

# One shared lock serializes model lifecycle operations against all generation paths.
generation_lock = threading.Lock()


def _runtime_system_prompt_lock(application: FastAPI) -> threading.RLock:
    """Return the app-owned prompt lock without importing the settings router."""
    lock = getattr(application.state, "system_prompt_lock", None)
    if lock is None:
        lock = threading.RLock()
        application.state.system_prompt_lock = lock
    return lock


def _ensure_generation_runtime(application: FastAPI) -> threading.Event:
    """Return the persistent event observed by the model's native abort callback."""
    event = getattr(application.state, "generation_cancel_event", None)
    if event is None:
        event = threading.Event()
        application.state.generation_cancel_event = event
    if not hasattr(application.state, "generation_active"):
        application.state.generation_active = False
    if not hasattr(application.state, "generation_phase"):
        application.state.generation_phase = "idle"
    if not hasattr(application.state, "generation_state_lock"):
        application.state.generation_state_lock = threading.RLock()
    if not hasattr(application.state, "abort_callback"):
        application.state.abort_callback = None
    if not hasattr(application.state, "abort_callback_status"):
        application.state.abort_callback_status = "not installed"
    return event


def _current_context_size(application: FastAPI) -> int:
    """Return the live llama.cpp context only while its native model is ready.

    Model unload closes the native context before clearing ``state.model``.
    Status polling can run during that interval, so it must use the already
    recorded settings rather than calling ``n_ctx()`` on a closing/closed model.
    The GPU lifecycle lock also prevents a close from racing a live context read.
    """
    with GPU_LIFECYCLE_LOCK:
        load_status = getattr(application.state, "load_status", "unloaded")
        model = (
            getattr(application.state, "model", None)
            if load_status == "ready"
            else None
        )
        if model is not None:
            context_value = getattr(model, "n_ctx", None)
            if context_value is not None:
                try:
                    actual_context = int(
                        context_value() if callable(context_value) else context_value
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not read the loaded model's runtime n_ctx: {exc}"
                    ) from exc
                if actual_context <= 0:
                    raise RuntimeError(
                        "The loaded model reported an invalid runtime n_ctx; "
                        "refusing to estimate a budget."
                    )
                return actual_context

        settings = getattr(application.state, "runtime_settings", None)
        if not settings:
            settings = getattr(application.state, "requested_runtime_settings", None)
        if isinstance(settings, dict) and settings.get("n_ctx") is not None:
            return int(settings["n_ctx"])
        return 0


def _clear_active_generation(application: FastAPI, cancel_event: threading.Event) -> None:
    """Mark the request inactive only after retrieval or native iteration has stopped."""
    with application.state.generation_state_lock:
        application.state.generation_active = False
        application.state.generation_phase = "idle"
        cancel_event.clear()


def _model_operation_registry(application: FastAPI) -> OperationRegistry | None:
    """Return the app-owned operation registry when the new API is active."""
    registry = getattr(application.state, "operation_registry", None)
    return registry if isinstance(registry, OperationRegistry) else None


def _check_model_operation(
    application: FastAPI, operation_id: str | None
) -> None:
    """Raise at a safe checkpoint when the model operation was stopped."""
    if not operation_id:
        return
    registry = _model_operation_registry(application)
    if registry is not None:
        registry.raise_if_cancelled(operation_id)


def _set_model_operation_phase(
    application: FastAPI,
    operation_id: str | None,
    phase: str,
    *,
    message: str = "",
) -> None:
    """Publish model-worker progress to the shared operation registry."""
    if not operation_id:
        return
    registry = _model_operation_registry(application)
    if registry is not None:
        registry.set_phase(operation_id, phase, message=message)


def _load_model_in_background(
    application: FastAPI,
    model_path: str,
    runtime_settings: dict[str, Any],
    model_info: dict[str, Any],
    *,
    release_generation_lock: bool = False,
    unload_existing: bool = False,
    operation_id: str | None = None,
) -> None:
    """Replace the current model, respecting cancellation at safe checkpoints.

    llama.cpp construction itself is native and cannot be interrupted safely.
    A Stop received during construction remains pending; when the constructor
    returns, the unpublished model is closed under the lifecycle lock instead
    of becoming the application's active model.
    """
    started_at = time.perf_counter()
    application.state.load_error = None
    application.state.load_started_at = started_at
    application.state.load_phase = "waiting_for_gpu"
    _set_model_operation_phase(
        application,
        operation_id,
        "waiting_for_gpu",
        message="Model load accepted. Waiting for the GPU lifecycle lock.",
    )
    model = None
    terminal_outcome = "failed"
    terminal_message = "Model loading failed."
    final_load_status = "unloaded"
    existing_model_preserved = True
    GPU_LIFECYCLE_LOCK.acquire()

    try:
        _check_model_operation(application, operation_id)
        application.state.load_status = "loading"
        application.state.load_phase = "verifying_model_file"
        _set_model_operation_phase(
            application, operation_id, "verifying_model_file",
            message="Checking the model SHA-256 (cached when the file metadata is unchanged).",
        )
        from .model_file_hashes import get_model_file_sha256

        # Verify before unloading a currently working model. The hash cache
        # avoids rereading large GGUFs unless their filesystem identity changes.
        get_model_file_sha256(
            model_path,
            cancel_check=lambda: _check_model_operation(application, operation_id),
        )
        _check_model_operation(application, operation_id)
        existing_model = getattr(application.state, "model", None)
        if unload_existing and existing_model is not None:
            application.state.load_status = "unloading"
            application.state.load_phase = "unloading_previous_model"
            registry = _model_operation_registry(application)
            if operation_id and registry is not None:
                may_begin_close = registry.set_phase_if_not_cancelled(
                    operation_id,
                    "unloading_previous_model",
                    message=(
                        "Closing the current model before replacement. Stop remains available, "
                        "but native close must finish before the replacement can be skipped."
                    ),
                )
                if not may_begin_close:
                    raise OperationCancelledError(
                        f"Model replacement {operation_id} was cancelled before closing the current model."
                    )
            print("Unloading currently loaded model before replacement...")
            # From this point onward the previous model may be partially closed
            # if native cleanup raises, so it must not be reported as ready.
            existing_model_preserved = False
            # Native close cannot be interrupted. A Stop received here is
            # honored immediately after close, before a replacement is built.
            existing_model.close()
            application.state.model = None
            application.state.model_path = None
            application.state.model_metadata = None
            application.state.runtime_settings = None
            application.state.requested_runtime_settings = None
            application.state.requested_model_info = None
            application.state.chat_template_parameters = set()
            application.state.abort_callback = None
            application.state.abort_callback_status = "not installed"
            print("Previous model unloaded.")
            application.state.model_load_report = None
        else:
            application.state.model_load_report = None

        _check_model_operation(application, operation_id)
        application.state.load_status = "loading"
        application.state.load_phase = "validating_model"
        _set_model_operation_phase(
            application, operation_id, "validating_model",
            message="Validating GGUF settings and preparing the runtime.",
        )
        validate_config(model_path)
        _check_model_operation(application, operation_id)
        print(f"Loading model from: {model_path}")
        model_kwargs = build_model_kwargs(model_path, runtime_settings)
        # Knowledge models retain their explicitly selected placement. GPU
        # allocation failures remain visible; never demote them to CPU here.
        print(
            f"GPU layers: {model_kwargs['n_gpu_layers']} | "
            f"Context: {model_kwargs['n_ctx']} | "
            f"KV cache: {runtime_settings['type_k']}/{runtime_settings['type_v']} | "
            f"Unified KV: {runtime_settings['kv_unified']}"
        )
        print(f"Load mode: {CHAT_LOAD_MODE_NAME} | Lazy mode: {LAZY_MODE}")
        print(
            f"CPU_MOE (force all MoE layers to CPU): {runtime_settings['cpu_moe']} | "
            f"N_CPU_MOE (partial offload count): {runtime_settings['n_cpu_moe']} | "
            f"MoE cache: {runtime_settings['moe_cache_size_gib']:.2f} GB | "
            f"CPU share: {runtime_settings['moe_cache_cpu_share']}"
        )
        print(
            f"MTP: {runtime_settings['enable_speculative_mtp']} | "
            f"draft_n_max: {runtime_settings['mtp_draft_n_max']}"
        )

        def publish_load_report(report: dict[str, Any]) -> None:
            application.state.model_load_report = report

        mtp_runtime_result: dict[str, str | None] = {}

        def publish_mtp_runtime_result(
            status: str, message: str | None = None,
        ) -> None:
            mtp_runtime_result["status"] = status
            mtp_runtime_result["message"] = message

        _check_model_operation(application, operation_id)
        application.state.load_phase = "constructing_native_model"
        _set_model_operation_phase(
            application, operation_id, "constructing_native_model",
            message=(
                "Initializing llama.cpp. Stop is pending until native construction "
                "returns; a cancelled model will be closed without activation."
            ),
        )
        # Pass GGUF training-context metadata only to the diagnostics layer.
        # It is not a llama.cpp constructor argument and does not change the
        # user's selected context for this load.
        diagnostic_settings = dict(runtime_settings)
        model = load_model_with_optional_mtp(
            model_kwargs,
            enable_speculative_mtp=bool(runtime_settings['enable_speculative_mtp']),
            mtp_draft_n_max=int(runtime_settings['mtp_draft_n_max']),
            mtp_draft_p_min=float(runtime_settings['mtp_draft_p_min']),
            runtime_settings=diagnostic_settings,
            analysis_callback=publish_load_report,
            mtp_status_callback=publish_mtp_runtime_result,
        )
        # Do not publish a model after a Stop requested during native loading.
        _check_model_operation(application, operation_id)
        application.state.load_phase = "validating_loaded_model"
        _set_model_operation_phase(
            application, operation_id, "validating_loaded_model",
            message="Native initialization finished; validating the model before activation.",
        )
        template_parameters = validate_embedded_chat_template(model)
        _check_model_operation(application, operation_id)

        model_metadata = getattr(model, "metadata", None)
        chat_template = (
            model_metadata.get("tokenizer.chat_template")
            if isinstance(model_metadata, dict)
            else None
        )
        extracted_system_prompt = extract_system_prompt_from_template(chat_template)

        cancel_event = _ensure_generation_runtime(application)
        abort_callback, abort_status = install_abort_callback(model, cancel_event)
        _check_model_operation(application, operation_id)

        def publish_model() -> None:
            """Publish the fully validated model as one final lifecycle commit."""
            with _runtime_system_prompt_lock(application):
                application.state.system_prompt_template = extracted_system_prompt
                application.state.system_prompt = extracted_system_prompt  # compatibility/status field
                application.state.system_prompt_sessions = {}
                application.state.system_prompt_revision = (
                    int(getattr(application.state, "system_prompt_revision", 0)) + 1
                )
            application.state.chat_template_parameters = template_parameters
            application.state.model = model
            application.state.model_path = model_path
            application.state.model_metadata = model_info
            mtp_status = mtp_runtime_result.get("status")
            if mtp_status in {
                "initialized", "api_unavailable", "configuration_unsupported",
            }:
                try:
                    mtp_message = mtp_runtime_result.get("message")
                    record_mtp_runtime_result(
                        application.state.mtp_runtime_history,
                        model_path,
                        status=mtp_status,
                        message=mtp_message,
                    )
                    model_info["mtp_runtime_status"] = mtp_status
                    model_info["mtp_runtime_message"] = mtp_message
                    if mtp_status != "initialized":
                        runtime_settings["enable_speculative_mtp"] = False
                        runtime_settings["mtp_draft_n_max"] = 0
                except (OSError, RuntimeError, ValueError):
                    pass
            application.state.runtime_settings = runtime_settings
            # Keep the last successfully loaded selection separate from live
            # fields, which are cleared when the model is unloaded. This lets
            # the next browser/OpenAI chat request reload the same model with
            # the same effective runtime settings without asking the user.
            application.state.last_loaded_model_path = str(model_path)
            application.state.last_loaded_runtime_settings = dict(runtime_settings)
            application.state.last_loaded_model_info = dict(model_info)
            application.state.requested_runtime_settings = None
            application.state.requested_model_info = None
            application.state.requested_model_path = None
            application.state.abort_callback = abort_callback
            application.state.abort_callback_status = abort_status
            application.state.load_error = None

        registry = _model_operation_registry(application)
        if operation_id and registry is not None:
            committed = registry.complete_with_commit(
                operation_id,
                publish_model,
                message="Model loaded successfully.",
            )
            if not committed:
                raise OperationCancelledError(
                    f"Model load operation {operation_id} was cancelled before activation."
                )
        else:
            publish_model()
        final_load_status = "ready"
        terminal_outcome = "completed"
        terminal_message = "Model loaded successfully."
        print(f"System prompt: {'reset from newly loaded GGUF chat template.' if extracted_system_prompt else 'no literal default found; prompt field starts empty.'}")
        print(f"Generation interruption: {abort_status}")
        print("Model loaded successfully. Browser chat server ready.")
    except OperationCancelledError as exc:
        terminal_outcome = "completed"
        terminal_message = str(exc)
        application.state.load_error = None
        if model is not None and model is not getattr(application.state, "model", None):
            try:
                _set_model_operation_phase(
                    application,
                    operation_id,
                    "closing_cancelled_model",
                    message=(
                        "Stop received during native construction. Closing the unpublished "
                        "model before releasing GPU resources."
                    ),
                )
                model.close()
                model = None
            except Exception as close_error:
                application.state.unpublished_model = model
                application.state.load_error = (
                    "Model loading was cancelled, but the unpublished native model "
                    "could not be closed. Restart the application before loading "
                    f"another model. Close error: {type(close_error).__name__}: {close_error}"
                )
                final_load_status = "error"
                terminal_message = application.state.load_error
        if final_load_status != "error":
            final_load_status = "ready" if getattr(application.state, "model", None) is not None else "unloaded"
        application.state.requested_model_path = None
        application.state.requested_runtime_settings = None
        application.state.requested_model_info = None
        application.state.load_phase = "cancelled"
        print(f"MODEL LOAD CANCELLED: {terminal_message}")
    except Exception as exc:
        if isinstance(exc, SpeculativeMTPInitializationError):
            try:
                record_mtp_runtime_result(
                    application.state.mtp_runtime_history,
                    model_path,
                    status="initialization_failed",
                    message=str(exc),
                )
                model_info["mtp_runtime_status"] = "initialization_failed"
                model_info["mtp_runtime_message"] = str(exc)
                defaults = model_info.get("defaults")
                if isinstance(defaults, dict):
                    defaults["enable_speculative_mtp"] = False
                    defaults["mtp_draft_n_max"] = 0
            except (OSError, RuntimeError, ValueError):
                pass
        # A constructed but unpublished model is closed before releasing the
        # GPU lifecycle lock. Never overwrite an existing active model pointer.
        if model is not None and model is not getattr(application.state, "model", None):
            try:
                model.close()
                model = None
            except Exception as close_error:
                application.state.unpublished_model = model
                print(
                    "WARNING: Failed to close partially initialized model: "
                    f"{type(close_error).__name__}: {close_error}"
                )
        application.state.load_error = f"{type(exc).__name__}: {exc}"
        application.state.requested_model_path = None
        application.state.requested_runtime_settings = None
        application.state.requested_model_info = None
        application.state.load_phase = "failed"
        terminal_message = application.state.load_error
        final_load_status = (
            "ready"
            if existing_model_preserved and getattr(application.state, "model", None) is not None
            else "error"
        )
        terminal_outcome = "failed"
        print(f"\nMODEL LOAD FAILED: {application.state.load_error}")
    finally:
        application.state.load_elapsed_seconds = round(
            time.perf_counter() - started_at, 2
        )
        GPU_LIFECYCLE_LOCK.release()
        if release_generation_lock:
            generation_lock.release()
        # Publish terminal model state only after the native lifecycle lock is free.
        application.state.load_status = final_load_status
        if final_load_status == "ready":
            application.state.load_phase = "ready"
        application.state.load_finished.set()
        registry = _model_operation_registry(application)
        if operation_id and registry is not None:
            try:
                registry.finish(
                    operation_id,
                    outcome=terminal_outcome,  # type: ignore[arg-type]
                    message=terminal_message,
                )
            except Exception as finish_error:
                print(f"WARNING: Could not finalize model operation: {finish_error}")


def _start_model_load(
    application: FastAPI,
    model_path: str,
    runtime_settings: dict[str, Any],
    model_info: dict[str, Any],
    *,
    lock_acquired: bool = False,
    operation_id: str | None = None,
) -> None:
    """Start a serialized model replacement, unloading the current model first."""
    if not lock_acquired and not generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="A generation or model operation is already running.",
        )

    has_existing_model = getattr(application.state, "model", None) is not None
    application.state.load_finished = threading.Event()
    application.state.load_status = "unloading" if has_existing_model else "loading"
    application.state.load_phase = "starting"
    application.state.load_operation_id = operation_id
    application.state.load_error = None
    application.state.requested_model_path = model_path
    application.state.requested_runtime_settings = runtime_settings
    application.state.requested_model_info = model_info
    application.state.load_started_at = time.perf_counter()
    application.state.load_elapsed_seconds = 0.0

    loader_thread = threading.Thread(
        target=_load_model_in_background,
        kwargs={
            "application": application,
            "model_path": model_path,
            "runtime_settings": runtime_settings,
            "model_info": model_info,
            "release_generation_lock": True,
            "unload_existing": True,
            "operation_id": operation_id,
        },
        name="gguf-model-loader",
        daemon=True,
    )
    application.state.loader_thread = loader_thread
    _set_model_operation_phase(
        application,
        operation_id,
        "starting_model_worker",
        message="Model load worker accepted. Waiting for the native lifecycle worker.",
    )
    try:
        loader_thread.start()
    except Exception:
        generation_lock.release()
        application.state.load_status = "ready" if has_existing_model else "unloaded"
        application.state.load_phase = "failed"
        application.state.load_operation_id = None
        application.state.load_error = "Could not start the model loader thread."
        application.state.requested_model_path = None
        application.state.requested_runtime_settings = None
        application.state.requested_model_info = None
        application.state.load_finished.set()
        raise


def _unload_model_in_background(
    application: FastAPI, operation_id: str | None = None
) -> None:
    """Unload the active model after the last cancellable safe point.

    Once the native ``close`` call starts it cannot be rolled back. The
    operation is marked non-cancellable immediately beforehand; a Stop that
    wins before that boundary preserves the currently loaded model.
    """
    unload_succeeded = False
    terminal_outcome = "failed"
    terminal_message = "Model unload failed."
    GPU_LIFECYCLE_LOCK.acquire()
    registry = _model_operation_registry(application)
    try:
        if operation_id and registry is not None:
            can_begin_close = registry.set_cancellable(
                operation_id,
                False,
                phase="closing_native_model",
                message="Releasing native model resources. This cleanup cannot be interrupted safely.",
            )
            if not can_begin_close:
                raise OperationCancelledError(
                    f"Model unload operation {operation_id} was cancelled before native cleanup."
                )
        model = application.state.model
        if model is not None:
            model.close()

        application.state.model = None
        application.state.model_path = None
        application.state.model_metadata = None
        application.state.runtime_settings = None
        application.state.requested_runtime_settings = None
        application.state.requested_model_info = None
        application.state.requested_model_path = None
        application.state.chat_template_parameters = set()
        application.state.abort_callback = None
        application.state.abort_callback_status = "not installed"
        application.state.load_error = None
        application.state.load_elapsed_seconds = 0.0
        application.state.load_phase = "unloaded"
        unload_succeeded = True
        terminal_outcome = "completed"
        terminal_message = "Model unloaded. Conversation history has been retained."
        print(terminal_message)
    except OperationCancelledError as exc:
        terminal_outcome = "completed"
        terminal_message = str(exc)
        application.state.load_phase = "cancelled"
    except Exception as exc:
        application.state.load_error = f"{type(exc).__name__}: {exc}"
        application.state.load_phase = "failed"
        terminal_message = application.state.load_error
        print(f"\nMODEL UNLOAD FAILED: {application.state.load_error}")
    finally:
        GPU_LIFECYCLE_LOCK.release()
        generation_lock.release()
        application.state.load_status = (
            "unloaded" if unload_succeeded else
            ("ready" if application.state.model is not None and application.state.load_phase == "cancelled" else "error")
        )
        application.state.load_finished.set()
        if operation_id and registry is not None:
            try:
                registry.finish(
                    operation_id,
                    outcome=terminal_outcome,  # type: ignore[arg-type]
                    message=terminal_message,
                )
            except Exception as finish_error:
                print(f"WARNING: Could not finalize unload operation: {finish_error}")


def acquire_chat_generation(application: FastAPI) -> bool:
    """Reserve generation atomically with chat-model readiness.

    Holding the reload lock across both readiness and generation-lock
    acquisition prevents Unload Models from slipping between the readiness
    check and the start of a request. Bulk unload takes this same lock before
    it waits for the generation lock; requests arriving during unload resume
    afterwards and lazily reload the remembered model.
    """
    reload_lock = getattr(application.state, "chat_model_reload_lock", None)
    if reload_lock is None:
        reload_lock = threading.RLock()
        application.state.chat_model_reload_lock = reload_lock

    with reload_lock:
        ensure_chat_model_loaded(application)
        return generation_lock.acquire(blocking=False)



def ensure_chat_model_loaded(application: FastAPI) -> dict[str, Any]:
    """Reload the last successfully selected chat GGUF when a request needs it.

    The remembered path/settings are deliberately separate from live model
    state. Unloading releases native resources but does not forget the user's
    last working selection. Concurrent first requests share one reload.
    """
    reload_lock = getattr(application.state, "chat_model_reload_lock", None)
    if reload_lock is None:
        reload_lock = threading.RLock()
        application.state.chat_model_reload_lock = reload_lock

    def ready_result() -> dict[str, Any] | None:
        model = getattr(application.state, "model", None)
        status = getattr(application.state, "load_status", "unloaded")
        if model is not None and status == "ready":
            return {
                "loaded": True,
                "already_loaded": True,
                "model_path": getattr(application.state, "model_path", None),
            }
        return None

    current = ready_result()
    if current is not None:
        return current

    with reload_lock:
        current = ready_result()
        if current is not None:
            return current

        status = getattr(application.state, "load_status", "unloaded")
        if status in {"loading", "unloading"}:
            finished = getattr(application.state, "load_finished", None)
            if finished is not None:
                finished.wait()
            current = ready_result()
            if current is not None:
                current["already_loaded"] = False
                return current
            status = getattr(application.state, "load_status", "unloaded")
            if status in {"loading", "unloading"}:
                raise RuntimeError(f"Chat model lifecycle did not finish (status: {status}).")

        unpublished_model = getattr(application.state, "unpublished_model", None)
        if unpublished_model is not None:
            raise RuntimeError(
                "A previous chat model could not be safely released. Restart InvenLens "
                "before loading another chat model."
            )

        remembered_path = (
            getattr(application.state, "last_loaded_model_path", None)
            or getattr(application.state, "model_path", None)
        )
        path_lookup_errors: list[str] = []
        if not remembered_path:
            try:
                from .model_locations import known_model_locations
                remembered_path = known_model_locations().get("chat")
            except Exception as exc:
                path_lookup_errors.append(
                    f"known model locations: {type(exc).__name__}: {exc}"
                )
                LOGGER.debug("Known chat-model path lookup failed; trying the default location.", exc_info=True)
        if not remembered_path:
            try:
                from .model_downloads import suggested_model
                suggested_path = suggested_model("chat").destination
                if suggested_path.is_file():
                    remembered_path = suggested_path
                else:
                    path_lookup_errors.append(f"default chat model was not found at {suggested_path}")
            except Exception as exc:
                path_lookup_errors.append(
                    f"default model location: {type(exc).__name__}: {exc}"
                )
                LOGGER.debug("Default chat-model path lookup failed.", exc_info=True)
        if not remembered_path:
            lookup_detail = (
                " Path lookup details: " + "; ".join(path_lookup_errors)
                if path_lookup_errors else ""
            )
            raise RuntimeError(
                "No previously loaded chat model is available. Load a GGUF model before sending a message."
                + lookup_detail
            )
        if path_lookup_errors:
            LOGGER.debug("Recovered chat-model path after an earlier lookup failure: %s", remembered_path)

        model_path = Path(remembered_path).expanduser().resolve(strict=True)
        if not model_path.is_file() or model_path.suffix.casefold() != ".gguf":
            raise RuntimeError(f"The last chat model is no longer available: {model_path}")

        model_info = getattr(application.state, "last_loaded_model_info", None)
        if not isinstance(model_info, dict) or not model_info:
            from .model.gguf_inspector import inspect_gguf_model
            model_info = inspect_gguf_model(str(model_path))

        runtime_settings = getattr(application.state, "last_loaded_runtime_settings", None)
        if not isinstance(runtime_settings, dict) or not runtime_settings:
            defaults = model_info.get("defaults")
            if not isinstance(defaults, dict):
                raise RuntimeError("The selected chat GGUF has no valid default runtime settings.")
            runtime_settings = dict(defaults)
            training_context = model_info.get("training_context_length")
            if not isinstance(training_context, int) or training_context < 256:
                raise RuntimeError(
                    "The selected chat GGUF has no valid n_ctx_train metadata; automatic reload was refused."
                )
            runtime_settings["training_context_length"] = training_context
            runtime_settings["n_ctx"] = min(
                int(runtime_settings.get("n_ctx") or 16_384), training_context
            )
        else:
            runtime_settings = dict(runtime_settings)
            training_context = model_info.get("training_context_length")
            if not isinstance(training_context, int) or training_context < 256:
                raise RuntimeError(
                    "The selected chat GGUF has no valid n_ctx_train metadata; automatic reload was refused."
                )
            selected_context = int(runtime_settings.get("n_ctx") or 0)
            if selected_context < 256 or selected_context > training_context:
                raise RuntimeError(
                    f"The remembered N_CTX ({selected_context:,}) is invalid for this model "
                    f"(n_ctx_train={training_context:,}). Reopen the model settings and load it again."
                )
            runtime_settings["training_context_length"] = training_context

        with application.state.lifecycle_lock:
            current = ready_result()
            if current is not None:
                return current
            status = getattr(application.state, "load_status", "unloaded")
            if status in {"loading", "unloading"}:
                finished = getattr(application.state, "load_finished", None)
            else:
                finished = None
                _start_model_load(
                    application, str(model_path), runtime_settings, model_info
                )
                finished = getattr(application.state, "load_finished", None)

        if finished is not None:
            finished.wait()
        current = ready_result()
        if current is not None:
            current["already_loaded"] = False
            return current
        detail = getattr(application.state, "load_error", None) or (
            f"Chat model reload ended with status '{getattr(application.state, 'load_status', 'unknown')}'."
        )
        raise RuntimeError(f"Could not reload the last chat model: {detail}")


def _restore_default_chat_model_on_startup(application: FastAPI) -> dict[str, Any]:
    """Load the suggested LFM chat GGUF when it exists in the default folder."""
    from .model_downloads import suggested_model
    from .model.gguf_inspector import inspect_gguf_model
    from .model_paths import find_model_file

    suggested = suggested_model("chat")
    model_path = find_model_file(suggested.destination_dir, suggested.filename)
    if model_path is None:
        print(
            f"Default chat model not found: {suggested.filename} "
            f"(checked {suggested.destination_dir}). No chat model was auto-loaded."
        )
        return {"status": "not_found", "model_path": None}

    if getattr(application.state, "model", None) is not None:
        return {
            "status": "already_loaded",
            "model_path": getattr(application.state, "model_path", None),
        }

    from .model_file_hashes import get_model_file_sha256

    print(f"Verifying default chat model SHA-256: {model_path}")
    get_model_file_sha256(model_path)
    print(f"Inspecting default chat model metadata: {model_path}")
    model_info = inspect_gguf_model(str(model_path))
    defaults = model_info.get("defaults")
    if not isinstance(defaults, dict):
        raise RuntimeError("The GGUF inspector did not return initial runtime settings.")
    runtime_settings = dict(defaults)
    training_context = model_info.get("training_context_length")
    if not isinstance(training_context, int) or training_context < 256:
        raise RuntimeError(
            "The default chat GGUF has no valid n_ctx_train; automatic loading was refused."
        )
    runtime_settings["training_context_length"] = training_context
    runtime_settings["n_ctx"] = min(
        int(runtime_settings.get("n_ctx") or 16_384), training_context
    )

    with application.state.lifecycle_lock:
        current = getattr(application.state, "load_status", "unloaded")
        if current == "ready" and getattr(application.state, "model", None) is not None:
            return {
                "status": "already_loaded",
                "model_path": getattr(application.state, "model_path", None),
            }
        if current in {"loading", "unloading"}:
            raise RuntimeError(
                f"Cannot auto-load the default chat model while model status is {current!r}."
            )
        _start_model_load(application, str(model_path), runtime_settings, model_info)

    finished = getattr(application.state, "load_finished", None)
    if finished is not None:
        finished.wait()
    final_status = getattr(application.state, "load_status", "error")
    if final_status != "ready":
        detail = getattr(application.state, "load_error", None) or "Unknown chat-model load error."
        raise RuntimeError(f"Automatic chat-model loading failed: {detail}")

    try:
        from .model_locations import remember_model_location

        remember_model_location("chat", model_path)
    except (OSError, RuntimeError, ValueError, KeyError):
        import logging

        logging.getLogger(__name__).exception(
            "Could not remember the automatically loaded chat-model path."
        )
    print(f"Default chat model loaded automatically: {model_path.name}")
    return {"status": "loaded", "model_path": str(model_path)}


def _restore_knowledge_models_on_startup(
    application: FastAPI, knowledge_service: Any,
) -> dict[str, dict[str, Any]]:
    """Load the default chat model first, then restore Knowledge models serially."""
    try:
        chat_result = _restore_default_chat_model_on_startup(application)
    except Exception as exc:
        import logging

        chat_result = {
            "status": "failed",
            "message": f"{type(exc).__name__}: {exc}",
        }
        logging.getLogger(__name__).exception(
            "Could not automatically load the default chat model: %s", exc
        )
    # Keep the chat result alongside Knowledge startup status. This is also
    # returned by the post-download initialization endpoint so the desktop
    # launcher can report what became available without requiring a restart.
    application.state.default_chat_model_restore_status = dict(chat_result)
    while True:
        status = getattr(application.state, "load_status", "unloaded")
        if status in {"loading", "unloading"}:
            finished = getattr(application.state, "load_finished", None)
            if finished is not None:
                finished.wait()
            continue
        with GPU_LIFECYCLE_LOCK:
            status = getattr(application.state, "load_status", "unloaded")
            if status in {"loading", "unloading"}:
                continue
            return knowledge_service.restore_saved_models_on_startup()
