"""Model browsing, GGUF analysis, loading and runtime status routes."""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from .api_models.model import ModelAnalyzeRequest, ModelLoadRequest
from .chat.tokenization import build_reasoning_options, count_chat_prompt_tokens
from .chat_attachments import append_pinned_attachment_context, load_chat_attachment
from .config import (
    MAX_TOKENS, kv_cache_type_id, validate_config,
)
from .diagnostics.recommendations import recalculate_placement_for_context_increase
from .model.gguf_inspector import estimate_placement_for_context, inspect_gguf_model
from . import model_runtime
from .session import get_session_store
from .operations import OperationCancelledError, OperationNotFoundError, OperationRegistry
from .model_paths import LLM_MODELS_DIR, ensure_model_directory

router = APIRouter()


def _model_operation_context(
    request: Request,
) -> tuple[OperationRegistry | None, str | None]:
    """Resolve and validate an optional operation ID for model lifecycle work."""
    operation_id = request.headers.get("X-Operation-ID")
    if not operation_id:
        return None, None
    registry = getattr(request.app.state, "operation_registry", None)
    if not isinstance(registry, OperationRegistry):
        raise HTTPException(status_code=503, detail="Operation tracking is unavailable.")
    try:
        operation = registry.get(operation_id)
    except OperationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Model operation not found.") from exc
    if not operation.kind.startswith("model."):
        raise HTTPException(
            status_code=409,
            detail="Operation ID does not belong to a model operation.",
        )
    if operation.terminal:
        raise HTTPException(
            status_code=409,
            detail="Model operation has already reached a terminal state.",
        )
    return registry, operation_id


def _check_model_operation(
    registry: OperationRegistry | None, operation_id: str | None
) -> None:
    """Raise at a cooperative checkpoint when Stop has been requested."""
    if registry is not None and operation_id:
        try:
            registry.raise_if_cancelled(operation_id)
        except OperationCancelledError as exc:
            raise HTTPException(
                status_code=409,
                detail="Model operation was cancelled.",
            ) from exc


def _finish_model_operation(
    registry: OperationRegistry | None,
    operation_id: str | None,
    *,
    outcome: str = "failed",
    message: str = "Model operation failed.",
) -> None:
    """Finalize route-owned model work that was not handed to a background worker."""
    if registry is None or not operation_id:
        return
    try:
        registry.finish(
            operation_id,
            outcome=outcome,  # type: ignore[arg-type]
            message=message,
        )
    except (OperationNotFoundError, ValueError):
        pass


def _open_gguf_file_dialog() -> str | None:
    """Open the host operating system's GGUF file picker.

    This is intended for the local desktop application (127.0.0.1). A browser
    file input cannot expose a full local path and uploading multi-gigabyte
    model files would create an unnecessary second copy.
    """
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        root.update_idletasks()
        selected = filedialog.askopenfilename(
            parent=root,
            title="Open GGUF model",
            initialdir=str(ensure_model_directory(LLM_MODELS_DIR)),
            filetypes=[("GGUF model files", "*.gguf")],
        )
        return selected or None
    finally:
        root.destroy()


def _validate_selected_model_path(model_path: str) -> str:
    """Resolve and validate the selected local GGUF path."""
    selected_path = Path(model_path).expanduser()
    if selected_path.suffix.lower() != ".gguf":
        raise HTTPException(
            status_code=400,
            detail="Please select a GGUF model file (*.gguf).",
        )
    try:
        resolved_path = selected_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Model file could not be found: {selected_path}",
        ) from exc
    if not resolved_path.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"Selected model path is not a file: {resolved_path}",
        )
    return str(resolved_path)


@router.get("/api/status")
def status(request: Request, session_id: str = "default") -> dict[str, Any]:
    """Return model and session configuration for the browser status bar."""
    session_store = get_session_store(request.app)
    session = session_store.get(session_id)
    with session.lock:
        thinking_enabled = session.thinking_enabled
        last_speed = session.last_speed_tokens_per_second
        status_messages = [dict(message) for message in session.messages]

    # Keep the native model alive for the complete tokenizer/context snapshot.
    # The unloader takes this same lock before closing the llama.cpp context.
    with model_runtime.GPU_LIFECYCLE_LOCK:
        model = getattr(request.app.state, "model", None)
        load_status = getattr(request.app.state, "load_status", "loading")
        context_size = model_runtime._current_context_size(request.app)
        context_is_estimate = False
        if model is not None and load_status == "ready":
            status_helpers = request.app.state.model_status_helpers
            include_documents = status_helpers["chat_includes_documents"](request.app, session_id)
            current_prompt, _edited, _template, _revision = status_helpers["get_session_system_prompt"](
                request.app, session_id, include_documents=include_documents
            )
            if status_messages and status_messages[0].get("role") == "system":
                status_messages[0]["content"] = current_prompt
            elif current_prompt:
                status_messages.insert(0, {"role": "system", "content": current_prompt})
            status_reasoning_options = build_reasoning_options(
                getattr(request.app.state, "chat_template_parameters", set()),
                thinking_enabled,
            )
            status_reasoning_prefix = (
                str(status_reasoning_options.get("reasoning_start"))
                if status_reasoning_options.get("reasoning_start_in_prompt")
                else None
            )
            status_generation_messages = status_helpers["build_generation_messages"](status_messages)
            append_pinned_attachment_context(
                status_generation_messages, load_chat_attachment(session_id), chat_id=session_id
            )
            context_used = count_chat_prompt_tokens(
                model, status_generation_messages, reasoning_prefix=status_reasoning_prefix
            )
            context_is_estimate = False
        else:
            # During loading/unloading/error there is no safe live tokenizer.
            # Keep the recorded context size, but report no active token usage.
            context_used = 0.0
            context_is_estimate = False
    context_left = max(0.0, context_size - context_used)
    load_started_at = getattr(request.app.state, "load_started_at", time.perf_counter())
    load_elapsed = (
        time.perf_counter() - load_started_at
        if load_status in {"loading", "unloading"}
        else getattr(request.app.state, "load_elapsed_seconds", 0.0)
    )
    startup_finished = getattr(request.app.state, "startup_model_restore_finished", None)
    if startup_finished is not None:
        startup_models_ready = bool(startup_finished.is_set())
    else:
        startup_thread = getattr(request.app.state, "default_model_startup_thread", None)
        startup_models_ready = startup_thread is None or not startup_thread.is_alive()
    startup_restore_status = dict(
        getattr(request.app.state, "startup_model_restore_status", {}) or {}
    )
    if not startup_restore_status:
        startup_restore_status = {
            "status": "completed" if startup_models_ready else "loading",
            "message": (
                "Initial model restoration is complete."
                if startup_models_ready else "Initial model restoration is still running."
            ),
            "models": {},
        }

    return {
        "loaded": model is not None and load_status == "ready",
        "startup_models_ready": startup_models_ready,
        "startup_model_restore_status": startup_restore_status,
        "load_status": load_status,
        "load_phase": getattr(request.app.state, "load_phase", "idle"),
        "load_operation_id": getattr(request.app.state, "load_operation_id", None),
        "load_error": getattr(request.app.state, "load_error", None),
        "load_elapsed_seconds": round(load_elapsed, 1),
        "model_path": getattr(request.app.state, "model_path", None),
        "system_prompt": str(getattr(request.app.state, "system_prompt", "")),
        "system_prompt_revision": int(getattr(request.app.state, "system_prompt_revision", 0)),
        "model_name": (
            Path(request.app.state.model_path).name
            if getattr(request.app.state, "model_path", None)
            else None
        ),
        "requested_model_name": (
            Path(request.app.state.requested_model_path).name
            if getattr(request.app.state, "requested_model_path", None)
            else None
        ),
        "thinking_enabled": thinking_enabled,
        "context_size": context_size,
        "max_tokens": MAX_TOKENS,
        "model_metadata": getattr(request.app.state, "model_metadata", None),
        "runtime_settings": getattr(request.app.state, "runtime_settings", None),
        "model_load_report": getattr(request.app.state, "model_load_report", None),
        "context_used": round(context_used, 2),
        "context_left": round(context_left, 2),
        "context_is_estimate": context_is_estimate,
        "speed_tokens_per_second": (
            round(last_speed, 2) if last_speed is not None else None
        ),
        "thinking_control_available": (
            "reasoning_budget"
            in getattr(request.app.state, "chat_template_parameters", set())
        ),
        "generation_active": bool(
            getattr(request.app.state, "generation_active", False)
        ),
        "generation_phase": getattr(request.app.state, "generation_phase", "idle"),
        "stop_supported": bool(
            getattr(request.app.state, "abort_callback", None) is not None
        ),
        "stop_mode": getattr(
            request.app.state,
            "abort_callback_status",
            "not installed",
        ),
    }


@router.post("/api/model/browse")
def browse_model_endpoint(request: Request) -> dict[str, Any]:
    """Open a native file dialog and return a selected GGUF path."""
    application = request.app
    with application.state.lifecycle_lock:
        current = getattr(application.state, "load_status", "unloaded")
        if current in {"loading", "unloading"} or model_runtime.generation_lock.locked():
            raise HTTPException(
                status_code=409,
                detail="Wait for the current generation or model operation to finish.",
            )

    try:
        selected_path = _open_gguf_file_dialog()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Could not open the native GGUF file dialog. "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc

    if not selected_path:
        return {"cancelled": True, "message": "Model selection cancelled."}

    resolved_path = _validate_selected_model_path(selected_path)
    return {
        "cancelled": False,
        "model_path": resolved_path,
        "model_name": Path(resolved_path).name,
    }


@router.post("/api/model/analyze")
def analyze_model_endpoint(
    body: ModelAnalyzeRequest,
    request: Request,
) -> dict[str, Any]:
    """Read GGUF metadata only; cancellation is checked before caching results."""
    registry, operation_id = _model_operation_context(request)
    if registry is not None and operation_id:
        operation = registry.get(operation_id)
        if operation.kind != "model.open_and_load":
            raise HTTPException(
                status_code=409,
                detail="GGUF inspection requires a model.open_and_load operation.",
            )
        if not registry.claim_phase(
            operation_id,
            ("starting",),
            "inspecting_gguf_metadata",
            message="Reading GGUF metadata; Stop will be applied at the next safe checkpoint.",
        ):
            raise HTTPException(
                status_code=409,
                detail="This model operation has already dispatched its inspection request.",
            )
    try:
        _check_model_operation(registry, operation_id)
        model_path = _validate_selected_model_path(body.model_path)
        _check_model_operation(registry, operation_id)
        try:
            model_info = inspect_gguf_model(model_path)
            from .model.mtp_runtime import apply_mtp_runtime_result

            apply_mtp_runtime_result(
                model_info,
                getattr(request.app.state, "mtp_runtime_history", {}),
                model_path,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Could not inspect GGUF metadata: {type(exc).__name__}: {exc}",
            ) from exc

        _check_model_operation(registry, operation_id)
        path_stat = Path(model_path).stat()
        _check_model_operation(registry, operation_id)
        cache = getattr(request.app.state, "gguf_analysis_cache", {})

        def publish_analysis() -> None:
            cache[model_path] = {
                "size": path_stat.st_size,
                "mtime_ns": path_stat.st_mtime_ns,
                "model_info": model_info,
            }
            request.app.state.gguf_analysis_cache = cache
            try:
                from .model_locations import remember_model_location

                remember_model_location("chat", model_path)
            except (OSError, RuntimeError, ValueError):
                logging.getLogger("invenlens.models").exception(
                    "Could not remember the selected chat-model location: %s", model_path
                )

        if registry is not None and operation_id:
            if not registry.apply_if_not_cancelled(operation_id, publish_analysis):
                raise HTTPException(status_code=409, detail="GGUF inspection was cancelled.")
            registry.set_phase(
                operation_id,
                "awaiting_load_dispatch",
                message="GGUF inspection completed. Preparing the model load request.",
            )
        else:
            publish_analysis()
        return {"model_info": model_info}
    except HTTPException as exc:
        if registry is not None and operation_id:
            outcome = "completed" if exc.status_code == 409 else "failed"
            _finish_model_operation(
                registry, operation_id, outcome=outcome,
                message="GGUF inspection cancelled." if exc.status_code == 409 else str(exc.detail),
            )
        raise
    except Exception as exc:
        _finish_model_operation(
            registry,
            operation_id,
            outcome="failed",
            message=f"GGUF inspection failed: {type(exc).__name__}: {exc}",
        )
        raise


def _recalculate_placement_for_selected_context(
    application: FastAPI,
    model_path: str,
    model_info: dict[str, Any],
    runtime_settings: dict[str, Any],
) -> str | None:
    """Recalculate layer placement when the user raises N_CTX above its suggestion.

    Initial inspection targets 16K (capped by n_ctx_train). After a measured
    load, a lower context recommendation may become the new comparison point.
    A manual increase above that point first reuses compatible measured
    allocations from the previous successful load. If those measurements are
    unavailable, it reruns the GGUF-size + KV estimate. A placement field that
    differs from the previous/default suggestion is treated as a manual override
    and is never replaced by the automatic recalculation.
    """
    defaults = model_info.get("defaults") if isinstance(model_info.get("defaults"), dict) else {}
    initial_context = int(defaults.get("n_ctx") or min(16_384, int(model_info["training_context_length"])))
    threshold_context = initial_context

    previous_report = getattr(application.state, "model_load_report", None)
    same_model = False
    placement_baseline: dict[str, Any] = defaults
    if isinstance(previous_report, dict):
        previous_path = previous_report.get("model_path")
        if previous_path:
            try:
                same_model = os.path.normcase(os.path.abspath(previous_path)) == os.path.normcase(os.path.abspath(model_path))
            except (OSError, TypeError, ValueError):
                same_model = False
            if same_model:
                recommendation = previous_report.get("recommended_settings")
                if isinstance(recommendation, dict) and recommendation.get("n_ctx") is not None:
                    threshold_context = min(threshold_context, int(recommendation["n_ctx"]))
                previous_settings = previous_report.get("current_settings")
                if isinstance(previous_settings, dict):
                    placement_baseline = previous_settings

    def was_manually_changed(key: str) -> bool:
        """Preserve a placement field changed from the last/default suggestion."""
        if key not in placement_baseline or key not in runtime_settings:
            return False
        try:
            if key == "cpu_moe":
                return bool(runtime_settings[key]) != bool(placement_baseline[key])
            return int(runtime_settings[key]) != int(placement_baseline[key])
        except (TypeError, ValueError):
            return runtime_settings.get(key) != placement_baseline.get(key)

    manual_n_gpu_layers = was_manually_changed("n_gpu_layers")
    manual_n_cpu_moe = was_manually_changed("n_cpu_moe")

    selected_context = int(runtime_settings["n_ctx"])
    if selected_context <= threshold_context:
        return None

    measured_settings, measured_reason = recalculate_placement_for_context_increase(
        previous_report,
        model_path=model_path,
        model_info=model_info,
        runtime_settings=runtime_settings,
    )
    if measured_settings is not None:
        adjusted_fields: list[str] = []
        preserved_fields: list[str] = []
        for key, manually_changed in (
            ("n_gpu_layers", manual_n_gpu_layers),
            ("n_cpu_moe", manual_n_cpu_moe),
        ):
            if manually_changed:
                preserved_fields.append(f"{key.upper()}={runtime_settings[key]}")
                continue
            suggested_value = measured_settings.get(key)
            if suggested_value is not None:
                runtime_settings[key] = int(suggested_value)
                adjusted_fields.append(f"{key.upper()}={runtime_settings[key]}")
        reason = measured_reason or "Recalculated layer placement using the previous measured VRAM profile."
        if adjusted_fields:
            reason += " Applied measured values: " + ", ".join(adjusted_fields) + "."
        if preserved_fields:
            reason += " Preserved manually edited values: " + ", ".join(preserved_fields) + "."
        return reason

    estimate = estimate_placement_for_context(
        model_info,
        n_ctx=selected_context,
        gpu_vram_gib=float(runtime_settings["gpu_vram_gib"]),
    )
    adjustment_parts = [
        f"Recalculated layer placement for N_CTX={selected_context:,} "
        f"(above the {threshold_context:,}-token suggestion)."
    ]

    if model_info.get("is_moe"):
        if not runtime_settings.get("cpu_moe") and not estimate["all_file_weights_may_fit"]:
            current_cpu_layers = int(runtime_settings.get("n_cpu_moe", 0))
            estimated_cpu_layers = int(estimate.get("suggested_n_cpu_moe", 0))
            maximum_moe_layers = int(
                model_info.get("moe_layer_count")
                or model_info.get("block_count")
                or 4096
            )
            target_cpu_layers = min(
                maximum_moe_layers,
                max(current_cpu_layers, estimated_cpu_layers),
            )
            if target_cpu_layers > current_cpu_layers and not manual_n_cpu_moe:
                runtime_settings["n_cpu_moe"] = target_cpu_layers
                adjustment_parts.append(
                    f"MoE: increased N_CPU_MOE from {current_cpu_layers} "
                    f"to {target_cpu_layers}; N_GPU_LAYERS remains "
                    f"{runtime_settings['n_gpu_layers']}."
                )
            elif manual_n_cpu_moe:
                adjustment_parts.append(
                    f"MoE: preserved manually edited N_CPU_MOE={current_cpu_layers}; "
                    "the GGUF estimate would suggest a larger CPU offload."
                )
            else:
                adjustment_parts.append(
                    f"MoE: kept N_CPU_MOE={current_cpu_layers}; the recalculated estimate "
                    "does not require additional expert offload."
                )
        else:
            adjustment_parts.append(
                "MoE: estimated weights and context fit; kept the selected expert placement."
            )
    else:
        estimated_gpu_layers = int(estimate.get("suggested_n_gpu_layers", -1))
        selected_gpu_layers = int(runtime_settings.get("n_gpu_layers", -1))
        if estimated_gpu_layers >= 0:
            target_gpu_layers = (
                estimated_gpu_layers
                if selected_gpu_layers < 0
                else min(selected_gpu_layers, estimated_gpu_layers)
            )
            if target_gpu_layers != selected_gpu_layers and not manual_n_gpu_layers:
                runtime_settings["n_gpu_layers"] = target_gpu_layers
                adjustment_parts.append(
                    f"Dense: reduced N_GPU_LAYERS from {selected_gpu_layers} "
                    f"to {target_gpu_layers} to make room for the larger KV cache."
                )
            elif manual_n_gpu_layers:
                adjustment_parts.append(
                    f"Dense: preserved manually edited N_GPU_LAYERS={selected_gpu_layers}; "
                    "the GGUF estimate would suggest fewer GPU layers."
                )
            else:
                adjustment_parts.append(
                    f"Dense: kept N_GPU_LAYERS={selected_gpu_layers}; the selected placement "
                    "already satisfies the recalculated estimate."
                )
        else:
            adjustment_parts.append(
                "Dense: estimated model weights and context fit; kept the selected GPU-layer placement."
            )

    adjustment_parts.append(str(estimate.get("note") or ""))
    return " ".join(part for part in adjustment_parts if part)


def _load_model_endpoint_impl(
    body: ModelLoadRequest, request: Request,
    registry: OperationRegistry | None = None, operation_id: str | None = None,
) -> dict[str, Any]:
    """Load the inspected GGUF with the user's explicit sidebar settings."""
    _check_model_operation(registry, operation_id)
    model_path = _validate_selected_model_path(body.model_path)
    application = request.app
    _check_model_operation(registry, operation_id)

    # Reuse metadata only while the same file size and mtime remain unchanged.
    path_stat = Path(model_path).stat()
    cache = getattr(application.state, "gguf_analysis_cache", {})
    cached = cache.get(model_path)
    if (
        cached is None
        or cached.get("size") != path_stat.st_size
        or cached.get("mtime_ns") != path_stat.st_mtime_ns
    ):
        try:
            model_info = inspect_gguf_model(model_path)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"GGUF inspection is required before loading: {type(exc).__name__}: {exc}",
            ) from exc
    else:
        model_info = cached["model_info"]
    _check_model_operation(registry, operation_id)

    try:
        runtime_settings = body.settings.normalized(is_moe=bool(model_info.get("is_moe")))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    training_context_limit = model_info.get("training_context_length")
    if not isinstance(training_context_limit, int) or training_context_limit < 256:
        raise HTTPException(
            status_code=422,
            detail="The selected GGUF has no valid n_ctx_train metadata. Model loading is refused; no context fallback is used.",
        )
    if runtime_settings["n_ctx"] > training_context_limit:
        raise HTTPException(
            status_code=422,
            detail=(
                f"N_CTX ({runtime_settings['n_ctx']:,}) exceeds this GGUF's maximum "
                f"context n_ctx_train ({training_context_limit:,})."
            ),
        )
    runtime_settings["training_context_length"] = training_context_limit

    _check_model_operation(registry, operation_id)
    try:
        placement_adjustment = _recalculate_placement_for_selected_context(
            application, model_path, model_info, runtime_settings
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not recalculate GPU/CPU layer placement for the selected context: {exc}",
        ) from exc

    _check_model_operation(registry, operation_id)
    if runtime_settings["cpu_moe"] and not model_info.get("is_moe"):
        raise HTTPException(
            status_code=422,
            detail="CPU_MOE force-all mode is only available for a detected MoE model.",
        )

    # Validate the effective values before unloading an existing model.
    try:
        validate_config(model_path)
        kv_cache_type_id(str(runtime_settings["type_k"]))
        kv_cache_type_id(str(runtime_settings["type_v"]))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _check_model_operation(registry, operation_id)
    with application.state.lifecycle_lock:
        _check_model_operation(registry, operation_id)
        current = getattr(application.state, "load_status", "unloaded")
        if current == "ready":
            if operation_id:
                model_runtime._start_model_load(
                    application, model_path, runtime_settings, model_info,
                    operation_id=operation_id,
                )
            else:
                model_runtime._start_model_load(
                    application, model_path, runtime_settings, model_info
                )
            return {
                "load_status": "unloading",
                "model_name": Path(model_path).name,
                "message": (
                    (placement_adjustment + " ") if placement_adjustment else ""
                ) + (
                    f"The current model will be unloaded before loading "
                    f"{Path(model_path).name} with the calculated settings."
                ),
                "effective_settings": dict(runtime_settings),
                "placement_adjustment": placement_adjustment,
            }
        if current == "loading":
            if operation_id:
                raise HTTPException(status_code=409, detail="A model load is already in progress.")
            return {
                "load_status": "loading",
                "message": "Model loading is already in progress.",
            }
        if current == "unloading":
            raise HTTPException(status_code=409, detail="Model unloading is still in progress.")
        if current == "error" and getattr(application.state, "model", None) is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "The previous unload did not complete cleanly. Restart the application "
                    "before attempting to load another model instance."
                ),
            )

        if operation_id:
            model_runtime._start_model_load(
                application, model_path, runtime_settings, model_info,
                operation_id=operation_id,
            )
        else:
            model_runtime._start_model_load(
                application, model_path, runtime_settings, model_info
            )
        return {
            "load_status": "loading",
            "model_name": Path(model_path).name,
            "message": (
                ((placement_adjustment + " ") if placement_adjustment else "")
                + f"Loading {Path(model_path).name} with the calculated settings."
            ),
            "effective_settings": dict(runtime_settings),
            "placement_adjustment": placement_adjustment,
        }


@router.post("/api/model/load")
def load_model_endpoint(body: ModelLoadRequest, request: Request) -> dict[str, Any]:
    """Validate settings, then hand the cancellable model operation to its worker."""
    registry, operation_id = _model_operation_context(request)
    if registry is not None and operation_id:
        operation = registry.get(operation_id)
        if operation.kind == "model.load":
            expected_phases = ("starting",)
        elif operation.kind == "model.open_and_load":
            expected_phases = ("awaiting_load_dispatch",)
        else:
            raise HTTPException(
                status_code=409,
                detail="This operation type cannot load a chat model.",
            )
        if not registry.claim_phase(
            operation_id,
            expected_phases,
            "validating_model_request",
            message="Validating the selected GGUF and effective runtime settings.",
        ):
            raise HTTPException(
                status_code=409,
                detail="This model operation has already dispatched its load request.",
            )
    try:
        return _load_model_endpoint_impl(
            body, request, registry=registry, operation_id=operation_id
        )
    except Exception as exc:
        if registry is not None and operation_id:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            cancelled = (
                isinstance(exc, HTTPException)
                and exc.status_code == 409
                and "cancel" in str(detail).lower()
            )
            _finish_model_operation(
                registry,
                operation_id,
                outcome="completed" if cancelled else "failed",
                message=str(detail)[:500],
            )
        raise


@router.post("/api/model/unload")
def unload_model_endpoint(request: Request) -> dict[str, Any]:
    """Unload the model, with cancellation available until native close starts."""
    registry, operation_id = _model_operation_context(request)
    application = request.app
    if registry is not None and operation_id:
        operation = registry.get(operation_id)
        if operation.kind != "model.unload":
            raise HTTPException(
                status_code=409,
                detail="This operation type cannot unload the chat model.",
            )
        if not registry.claim_phase(
            operation_id,
            ("starting",),
            "validating_unload_request",
            message="Checking whether the model can be unloaded safely.",
        ):
            raise HTTPException(
                status_code=409,
                detail="This model operation has already dispatched its unload request.",
            )
    try:
        _check_model_operation(registry, operation_id)
        with application.state.lifecycle_lock:
            _check_model_operation(registry, operation_id)
            current = getattr(application.state, "load_status", "unloaded")
            if current == "unloaded":
                result = {"load_status": "unloaded", "message": "Model is already unloaded."}
                _finish_model_operation(
                    registry, operation_id, outcome="completed", message=result["message"]
                )
                return result
            if current != "ready":
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot unload while model status is '{current}'.",
                )
            if not model_runtime.generation_lock.acquire(blocking=False):
                raise HTTPException(
                    status_code=409,
                    detail="A response is still being generated. Wait until it finishes before unloading.",
                )

            application.state.load_finished = threading.Event()
            application.state.load_status = "unloading"
            application.state.load_phase = "waiting_for_gpu"
            application.state.load_operation_id = operation_id
            application.state.load_started_at = time.perf_counter()
            application.state.load_elapsed_seconds = 0.0
            application.state.load_error = None
            if registry is not None and operation_id:
                registry.set_phase(
                    operation_id,
                    "waiting_for_gpu",
                    message="Unload accepted. Waiting for the GPU lifecycle lock.",
                )
            worker = threading.Thread(
                target=model_runtime._unload_model_in_background,
                args=(application, operation_id),
                name="gguf-model-unloader",
                daemon=True,
            )
            application.state.unloader_thread = worker
            try:
                worker.start()
            except Exception:
                model_runtime.generation_lock.release()
                application.state.load_status = "ready"
                application.state.load_phase = "idle"
                application.state.load_operation_id = None
                application.state.load_finished.set()
                raise

            return {
                "load_status": "unloading",
                "message": "Model unload started. Stop is available until native cleanup begins.",
            }
    except Exception as exc:
        if registry is not None and operation_id:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            cancelled = (
                isinstance(exc, HTTPException)
                and "cancel" in str(detail).lower()
            )
            _finish_model_operation(
                registry,
                operation_id,
                outcome="completed" if cancelled else "failed",
                message=str(detail)[:500],
            )
        raise

@router.post("/api/models/unload-all")
def unload_all_models_endpoint(request: Request) -> dict[str, Any]:
    """Unload chat, reranker and embedder sequentially without forgetting selections.

    The endpoint waits for current generation and ingestion work to finish,
    blocks new ingestion submissions during the handoff, and holds the shared
    lifecycle locks across the complete sequence so no model can be reloaded
    between individual unload steps.
    """
    application = request.app
    bulk_lock = getattr(application.state, "bulk_model_unload_lock", None)
    if bulk_lock is None:
        bulk_lock = threading.Lock()
        application.state.bulk_model_unload_lock = bulk_lock
    if not bulk_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A model unload operation is already running.")

    service = getattr(application.state, "knowledge", None)
    lifecycle_lock = getattr(application.state, "lifecycle_lock", None)
    chat_reload_lock = getattr(application.state, "chat_model_reload_lock", None)
    if chat_reload_lock is None:
        chat_reload_lock = threading.RLock()
        application.state.chat_model_reload_lock = chat_reload_lock
    chat_reload_acquired = False
    lifecycle_acquired = False
    generation_acquired = False
    ingestion_flag_set = False
    steps: list[dict[str, Any]] = []
    errors: list[str] = []

    try:
        # Startup restoration may be loading any of the three native models.
        # Let that one-time process finish before taking the lifecycle locks.
        startup_thread = getattr(application.state, "default_model_startup_thread", None)
        if startup_thread is not None and startup_thread is not threading.current_thread():
            startup_thread.join()

        # Serialize the complete readiness-to-generation handoff with chat
        # requests. Requests arriving during this operation wait here and then
        # lazily reload the remembered chat model after all native unloads.
        chat_reload_lock.acquire()
        chat_reload_acquired = True

        if lifecycle_lock is not None:
            lifecycle_lock.acquire()
            lifecycle_acquired = True

        load_finished = getattr(application.state, "load_finished", None)
        if load_finished is not None:
            load_finished.wait()

        # Serialize against browser chat, OpenAI-compatible generation and the
        # background chat-model load/unload workers. This may wait for a live
        # response to finish; it never interrupts native generation.
        model_runtime.generation_lock.acquire()
        generation_acquired = True

        if service is not None:
            jobs_lock = getattr(service, "_jobs_lock", None)
            if jobs_lock is not None:
                with jobs_lock:
                    if getattr(service, "_bulk_unload_in_progress", False):
                        raise HTTPException(status_code=409, detail="Model unloading is already active.")
                    service._bulk_unload_in_progress = True
                    ingestion_flag_set = True
            ingestion_queue = getattr(service, "_ingestion_queue", None)
            if ingestion_queue is not None:
                # Already accepted work is allowed to finish using the current
                # models. The submission guard prevents new jobs joining the queue.
                ingestion_queue.join()

        def unload_chat_resources() -> None:
            """Close active and unpublished chat contexts without double-closing."""
            chat_close_errors: list[str] = []
            active_model = getattr(application.state, "model", None)
            if active_model is not None:
                if not getattr(application.state, "last_loaded_model_path", None):
                    application.state.last_loaded_model_path = getattr(
                        application.state, "model_path", None
                    )
                if not getattr(application.state, "last_loaded_runtime_settings", None):
                    runtime_values = getattr(application.state, "runtime_settings", None)
                    application.state.last_loaded_runtime_settings = (
                        dict(runtime_values) if isinstance(runtime_values, dict) else None
                    )
                if not getattr(application.state, "last_loaded_model_info", None):
                    model_values = getattr(application.state, "model_metadata", None)
                    application.state.last_loaded_model_info = (
                        dict(model_values) if isinstance(model_values, dict) else None
                    )
                try:
                    active_model.close()
                except Exception as exc:
                    chat_close_errors.append(
                        f"active chat model: {type(exc).__name__}: {exc}"
                    )
                else:
                    application.state.model = None
                    application.state.model_path = None
                    application.state.model_metadata = None
                    application.state.runtime_settings = None
                    application.state.model_load_report = None
                    application.state.chat_template_parameters = set()
                    application.state.abort_callback = None
                    application.state.abort_callback_status = "not installed"
                    if getattr(application.state, "unpublished_model", None) is active_model:
                        application.state.unpublished_model = None
                    active_model = None
                    gc.collect()

            unpublished_model = getattr(application.state, "unpublished_model", None)
            if unpublished_model is not None and unpublished_model is not active_model:
                try:
                    unpublished_model.close()
                except Exception as exc:
                    chat_close_errors.append(
                        f"unpublished chat model: {type(exc).__name__}: {exc}"
                    )
                else:
                    application.state.unpublished_model = None
                    unpublished_model = None
                    gc.collect()

            if chat_close_errors:
                application.state.load_status = "error"
                application.state.load_phase = "unload_failed"
                application.state.load_error = "; ".join(chat_close_errors)
                finished = getattr(application.state, "load_finished", None)
                if finished is not None:
                    finished.set()
                steps.append({
                    "model": "chat", "unloaded": False,
                    "error": application.state.load_error,
                })
                raise RuntimeError(application.state.load_error)

            application.state.requested_model_path = None
            application.state.requested_runtime_settings = None
            application.state.requested_model_info = None
            application.state.load_error = None
            application.state.load_operation_id = None
            application.state.load_started_at = time.perf_counter()
            application.state.load_elapsed_seconds = 0.0
            application.state.load_phase = "unloaded"
            application.state.load_status = "unloaded"
            finished = getattr(application.state, "load_finished", None)
            if finished is not None:
                finished.set()
            steps.append({"model": "chat", "unloaded": True})

        if service is None:
            with model_runtime.GPU_LIFECYCLE_LOCK:
                try:
                    unload_chat_resources()
                except Exception as exc:
                    errors.append(f"chat model: {type(exc).__name__}: {exc}")
        else:
            # Match the service's established lock order: library switch, GPU,
            # then index. RLocks allow the existing unload methods to re-enter.
            with (
                service.library_switch_lock,
                model_runtime.GPU_LIFECYCLE_LOCK,
                service.index_lock,
            ):
                try:
                    unload_chat_resources()
                except Exception as exc:
                    application.state.load_status = "error"
                    application.state.load_phase = "unload_failed"
                    application.state.load_error = f"{type(exc).__name__}: {exc}"
                    errors.append(f"chat model: {type(exc).__name__}: {exc}")

                for label, unload_method in (
                    ("reranker", getattr(service, "unload_reranker", None)),
                    ("embedder", getattr(service, "unload_embedder", None)),
                ):
                    if not callable(unload_method):
                        steps.append({"model": label, "unloaded": False, "skipped": True})
                        continue
                    try:
                        unload_method()
                        steps.append({"model": label, "unloaded": True})
                    except Exception as exc:
                        message = f"{label}: {type(exc).__name__}: {exc}"
                        errors.append(message)
                        steps.append({"model": label, "unloaded": False, "error": message})

        # A model-close failure is reported without erasing its live reference.
        chat_still_present = bool(
            getattr(application.state, "model", None) is not None
            or getattr(application.state, "unpublished_model", None) is not None
        )
        if chat_still_present:
            application.state.load_status = "error"
            if not getattr(application.state, "load_error", None):
                application.state.load_error = "The chat model could not be fully unloaded."
        else:
            application.state.load_status = "unloaded"
            application.state.load_phase = "unloaded"
            application.state.load_error = None
            finished = getattr(application.state, "load_finished", None)
            if finished is not None:
                finished.set()

        success = not errors
        message = (
            "All models unloaded. The last selected chat model, embedder, reranker and library settings were retained; models will load again automatically when needed."
            if success else
            "Model unload finished with errors. See the error list; failed models may still hold native resources."
        )
        return {"success": success, "steps": steps, "errors": errors, "message": message}
    except HTTPException:
        raise
    except Exception as exc:
        logger = logging.getLogger("invenlens.models")
        logger.exception("Unload-all operation failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Could not unload all models: {type(exc).__name__}: {exc}",
        ) from exc
    finally:
        if ingestion_flag_set and service is not None:
            jobs_lock = getattr(service, "_jobs_lock", None)
            if jobs_lock is not None:
                with jobs_lock:
                    service._bulk_unload_in_progress = False
        if generation_acquired:
            model_runtime.generation_lock.release()
        if lifecycle_acquired and lifecycle_lock is not None:
            lifecycle_lock.release()
        if chat_reload_acquired:
            chat_reload_lock.release()
        bulk_lock.release()


@router.post("/api/models/initialize-defaults")
def initialize_downloaded_default_models_endpoint(request: Request) -> dict[str, Any]:
    """Initialize default models after the desktop downloader publishes files.

    The server's initial restore can run before a first-run download has
    completed. The desktop controller calls this endpoint once all selected
    downloads have finished, allowing the same startup discovery, SHA checks,
    chat auto-load, embedder registration/library creation and reranker load
    to run again without restarting the application.
    """
    application = request.app
    knowledge_service = getattr(application.state, "knowledge", None)
    if knowledge_service is None:
        raise HTTPException(status_code=503, detail="Knowledge service is not ready.")

    # Do not race the original startup pass. It may have observed missing
    # files; wait for it to finish, then perform a fresh pass against disk.
    startup_thread = getattr(application.state, "default_model_startup_thread", None)
    if startup_thread is not None and startup_thread is not threading.current_thread():
        startup_thread.join()

    restore_lock = getattr(application.state, "default_model_restore_lock", None)
    if restore_lock is None:
        restore_lock = threading.Lock()
        application.state.default_model_restore_lock = restore_lock

    # Share the unload-all exclusion lock: a desktop unload action and a
    # post-download load/registration pass must never run native cleanup and
    # native constructors at the same time.
    bulk_lock = getattr(application.state, "bulk_model_unload_lock", None)
    if bulk_lock is None:
        bulk_lock = threading.Lock()
        application.state.bulk_model_unload_lock = bulk_lock

    with bulk_lock, restore_lock:
        try:
            knowledge_status = model_runtime._restore_default_models_on_startup(
                application, knowledge_service
            )
        except Exception as exc:
            logging.getLogger(__name__).exception(
                "Could not initialize default models after download."
            )
            raise HTTPException(
                status_code=500,
                detail=f"Default model initialization failed: {type(exc).__name__}: {exc}",
            ) from exc

        chat_status = dict(
            getattr(application.state, "default_chat_model_restore_status", {})
        )
        failed = chat_status.get("status") == "failed" or any(
            entry.get("status") == "failed"
            for entry in knowledge_status.values()
            if isinstance(entry, dict)
        )
        return {
            "success": not failed,
            "chat": chat_status,
            "knowledge": knowledge_status,
            "message": (
                "Default model initialization completed with errors."
                if failed else
                "Default model initialization completed. Available models are ready."
            ),
        }

