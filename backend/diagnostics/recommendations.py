"""Orchestrate load analysis and assemble model-placement recommendations."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..config import (
    CPU_MOE,
    MOE_CACHE_CPU_SHARE,
    MOE_CACHE_SIZE,
    N_CPU_MOE,
    N_GPU_LAYERS,
    TYPE_K,
    TYPE_V,
    VRAM_SAFETY_MARGIN_MIB,
)
from .dense import (
    _recommend_dense_model,
    _CONTEXT_GROWTH_SAFETY_FACTOR,
    _DENSE_TARGET_HEADROOM_AFTER_MARGIN_MIB,
)
from .gpu import (
    _device_info,
    _last_int,
    _max_per_cuda_device,
    _model_parameter_label,
    _sum_mib,
)
from .logs import _parse_kv_cache_allocations
from .moe import _conservative_moe_recommendation, _recommend_moe_model
from .profiles import (
    _DEFAULT_PROFILE_PATH,
    _gpu_requirement,
    _load_profiles,
    _normalise_path,
    _profile_identity,
    _same_identity,
)
from .settings import (
    _as_positive_int,
    _recommended_settings_payload,
)


def recalculate_placement_for_context_increase(
    previous_report: dict[str, Any] | None,
    *,
    model_path: str | os.PathLike[str],
    model_info: dict[str, Any],
    runtime_settings: dict[str, Any],
    profile_path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Use the previous successful load measurements to re-budget a higher N_CTX.

    Dense models reduce GPU layers using the measured full-model layer cost and
    context-dependent GPU-buffer growth. MoE models increase CPU expert layers
    using the saved piecewise measured allocation curve. Returns ``None`` when
    the previous report lacks sufficient compatible measurements; the caller
    can then use the metadata-only first-load estimate.
    """
    if not isinstance(previous_report, dict):
        return None, None
    if previous_report.get("load_succeeded") is False:
        # A partial/failed constructor may still expose diagnostic allocations,
        # but they are not a trustworthy baseline for a higher-context load.
        return None, None
    try:
        same_path = _normalise_path(os.fspath(previous_report.get("model_path") or "")) == _normalise_path(os.fspath(model_path))
    except (TypeError, ValueError):
        same_path = False
    if not same_path:
        return None, None

    allocation = previous_report.get("allocation") or {}
    hardware = previous_report.get("hardware") or {}
    model = previous_report.get("model") or {}
    current = previous_report.get("current_settings") or {}
    baseline_context = _as_positive_int(allocation.get("configured_context"))
    selected_context = _as_positive_int(runtime_settings.get("n_ctx"))
    total_vram = _as_positive_int(hardware.get("total_vram_mib"))
    base_kv = allocation.get("kv_cache_at_fixed_context_mib")
    gpu_model = allocation.get("gpu_model_mib")
    other_gpu = allocation.get("other_gpu_buffers_mib")
    if (
        baseline_context is None or selected_context is None
        or selected_context <= baseline_context
        or total_vram is None or base_kv is None
        or gpu_model is None or other_gpu is None
    ):
        return None, None

    base_kv_mib = float(base_kv)
    target_kv_mib = base_kv_mib * selected_context / baseline_context
    delta_tokens = selected_context - baseline_context
    moe_cache_mib = float(allocation.get("moe_cache_mib") or 0.0)
    safety_margin_mib = float(allocation.get("safety_margin_mib") or VRAM_SAFETY_MARGIN_MIB)
    free_before = hardware.get("free_vram_before_load_mib")
    budget_mib = float(total_vram)
    if free_before is not None and float(free_before) > 0:
        budget_mib = min(budget_mib, float(free_before))

    if model_info.get("is_moe"):
        projected_required = (
            float(gpu_model) + moe_cache_mib + target_kv_mib
            + float(other_gpu)
        )
        # Reserve a 10% cushion on additional context-dependent allocation.
        projected_required += max(0.0, target_kv_mib - base_kv_mib) * 0.10
        current_n_cpu = int(current.get("n_cpu_moe", 0))
        baseline_settings = {
            **current,
            "n_ctx": baseline_context,
            "training_context_length": int(
                model.get("training_context_length")
                or model_info.get("training_context_length")
                or runtime_settings.get("training_context_length")
            ),
        }
        # Carry the same lightweight file identity used by the measured
        # profile so context recalculation reuses only samples for this GGUF.
        model_fingerprint = model.get("file_fingerprint")
        if model_fingerprint:
            baseline_settings["model_fingerprint"] = model_fingerprint
            baseline_settings["model_file_size"] = model.get("file_size_bytes")
        cache_validation = previous_report.get("kv_cache_setting_validation") or {}
        for actual_key, setting_key, requested_key in (
            ("actual_type_k", "effective_type_k", "type_k"),
            ("actual_type_v", "effective_type_v", "type_v"),
        ):
            actual_types = cache_validation.get(actual_key)
            if isinstance(actual_types, list) and len(actual_types) == 1:
                baseline_settings[setting_key] = actual_types
                baseline_settings[requested_key] = actual_types[0]
        identity = _profile_identity(
            architecture=model.get("architecture") or model_info.get("architecture"),
            model_params=model.get("model_parameter_label"),
            block_count=model.get("block_count") or model_info.get("block_count"),
            expert_count=model.get("expert_count") or model_info.get("expert_count"),
            device_name=hardware.get("gpu_name"),
            total_vram=total_vram,
            model_path=model_path,
            runtime_settings=baseline_settings,
        )
        profile_file = Path(profile_path) if profile_path is not None else _DEFAULT_PROFILE_PATH
        matching_profiles = [
            item for item in _load_profiles(profile_file)
            if _same_identity(item.get("identity", {}), identity)
        ]
        current_sample = {
            "n_cpu_moe": current_n_cpu,
            "n_gpu_layers": int(current.get("n_gpu_layers", -1)),
            "cpu_moe": bool(current.get("cpu_moe", False)),
            "gpu_model_mib": float(gpu_model),
            "host_experts_mib": allocation.get("host_experts_mib"),
            "host_experts_reported": allocation.get("host_experts_mib") is not None,
            "cpu_mapped_mib": float(allocation.get("cpu_mapped_model_mib") or 0.0),
            "model_weight_buffers_total_mib": float(
                allocation.get("model_weight_buffers_total_mib") or gpu_model
            ),
            "moe_cache_mib": moe_cache_mib,
            "kv_mib": target_kv_mib,
            "other_gpu_mib": float(other_gpu),
            "free_before_mib": float(free_before) if free_before is not None else None,
            "total_vram_mib": float(total_vram),
            "moe_cache_size": int(float(current.get("moe_cache_size_gib", 0.0)) * (1024**3)),
            "moe_cache_cpu_share": float(current.get("moe_cache_cpu_share", 0.0)),
        }
        suggested, reason, details = _conservative_moe_recommendation(
            settings=runtime_settings,
            current_sample=current_sample,
            profiles=matching_profiles,
            total_vram_mib=float(total_vram),
            free_vram_mib=float(free_before) if free_before is not None else None,
            required_gpu_mib=projected_required,
            safety_margin_mib=safety_margin_mib,
            architecture=model.get("architecture") or model_info.get("architecture"),
            block_count=model.get("block_count") or model_info.get("block_count"),
            repeating_layers_loaded=allocation.get("repeating_layers_loaded"),
        )
        if suggested is None:
            return None, None
        effective = dict(runtime_settings)
        # Preserve any greater CPU offload already selected by the user.
        effective["n_cpu_moe"] = max(
            int(runtime_settings.get("n_cpu_moe", 0)),
            int(suggested.get("n_cpu_moe", current_n_cpu)),
        )
        suggested_gpu = int(suggested.get("n_gpu_layers", effective.get("n_gpu_layers", -1)))
        selected_gpu = int(effective.get("n_gpu_layers", -1))
        if suggested_gpu >= 0:
            effective["n_gpu_layers"] = suggested_gpu if selected_gpu < 0 else min(selected_gpu, suggested_gpu)
        moved = effective["n_cpu_moe"] - int(runtime_settings.get("n_cpu_moe", 0))
        reason_text = (
            f"Measured-context recalculation: requested {selected_context:,} tokens "
            f"versus previous measured {baseline_context:,}; MoE CPU offload "
            f"is now N_CPU_MOE={effective['n_cpu_moe']} ({moved} additional layer(s) "
            f"beyond the selected value). {reason}"
        )
        return effective, reason_text

    # Dense model: use the measured full-model size, per-layer cost, and
    # context growth from the previous successful load when available.
    full_model_mib = allocation.get("estimated_full_gpu_model_mib")
    physical_total = _as_positive_int(allocation.get("physical_layers_total"))
    growth_rate = (previous_report.get("dense_profile") or {}).get(
        "context_growth_mib_per_token"
    )
    if full_model_mib is None or physical_total is None:
        return None, None
    layer_cost = float(full_model_mib) / physical_total
    if layer_cost <= 0:
        return None, None
    if growth_rate is not None and float(growth_rate) > 0:
        projected_non_model = (
            base_kv_mib + float(other_gpu) + moe_cache_mib
            + delta_tokens * float(growth_rate) * _CONTEXT_GROWTH_SAFETY_FACTOR
        )
    else:
        projected_non_model = target_kv_mib + float(other_gpu) + moe_cache_mib
    target_headroom = _DENSE_TARGET_HEADROOM_AFTER_MARGIN_MIB
    allowed_model_mib = max(
        0.0,
        budget_mib - safety_margin_mib - target_headroom - projected_non_model,
    )
    maximum_gpu_layers = min(
        physical_total, max(0, int(math.floor(allowed_model_mib / layer_cost)))
    )
    selected_gpu_layers = int(runtime_settings.get("n_gpu_layers", -1))
    selected_physical_layers = (
        physical_total if selected_gpu_layers < 0
        else min(physical_total, selected_gpu_layers + 1) if selected_gpu_layers > 0
        else 0
    )
    target_physical_layers = min(selected_physical_layers, maximum_gpu_layers)
    effective = dict(runtime_settings)
    if target_physical_layers < selected_physical_layers:
        effective["n_gpu_layers"] = (
            -1 if target_physical_layers >= physical_total
            else max(0, target_physical_layers - 1)
        )
        reason = (
            f"Measured-context recalculation: requested {selected_context:,} tokens "
            f"versus previous measured {baseline_context:,}; dense GPU placement "
            f"reduced from N_GPU_LAYERS={selected_gpu_layers} to "
            f"{effective['n_gpu_layers']} ({selected_physical_layers - target_physical_layers} "
            f"fewer physical layers on GPU)."
        )
        return effective, reason
    return effective, (
        f"Measured-context recalculation: requested {selected_context:,} tokens "
        f"versus previous measured {baseline_context:,}; selected dense GPU-layer "
        "placement already fits the measured VRAM budget."
    )


def estimate_optimal_parameters(
    log_lines: list[str],
    *,
    model_path: str | os.PathLike[str] | None = None,
    profile_path: str | os.PathLike[str] | None = None,
    runtime_settings: dict[str, Any] | None = None,
    model_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Print and return recommendations from measured allocations and load history.

    Crucially, host-expert memory is not divided by ``block_count``. It is a
    measurement of the bytes currently residing on the host, not a uniform
    per-layer cost. Different ``N_CPU_MOE`` values are compared using measured
    GPU model-buffer sizes saved from earlier loads of the same model/GPU.
    """
    log_text = "\n".join(log_lines)
    settings = dict(runtime_settings or {})
    gguf_info = model_info if isinstance(model_info, dict) else {}
    profile_identity_settings = dict(settings)
    # N_CTX must come from the inspected model settings. Runtime log values
    # describe an allocation; they are measurements only and never defaults.
    if settings.get("n_ctx") is None:
        raise ValueError("runtime_settings['n_ctx'] is required; no context fallback is used.")
    if settings.get("training_context_length") is None:
        raise ValueError(
            "runtime_settings['training_context_length'] (GGUF n_ctx_train) is required; "
            "no context fallback is used."
        )
    current_n_ctx = _as_positive_int(settings["n_ctx"])
    training_context_limit = _as_positive_int(settings["training_context_length"])
    if current_n_ctx is None or current_n_ctx < 256:
        raise ValueError("runtime_settings['n_ctx'] must be at least 256 tokens.")
    if training_context_limit is None or training_context_limit < 256:
        raise ValueError("GGUF n_ctx_train must be at least 256 tokens; no context fallback is used.")
    settings["n_ctx"] = current_n_ctx
    settings["training_context_length"] = training_context_limit
    # Preserve the measured/current setting separately for reporting. Every
    # next-load recommendation starts from a context that is valid for this GGUF.
    if current_n_ctx > training_context_limit:
        raise ValueError(
            f"Configured N_CTX ({current_n_ctx:,}) exceeds GGUF n_ctx_train "
            f"({training_context_limit:,}); load and analysis are refused."
        )
    recommendation_settings = dict(settings)

    def format_recommended_context(payload: dict[str, Any]) -> str:
        recommended_context = int(payload["n_ctx"])
        suffix = (
            "  # reduced within GGUF n_ctx_train for VRAM headroom"
            if recommended_context < current_n_ctx
            else "  # unchanged"
        )
        return f"  N_CTX = {recommended_context}{suffix}"

    current_n_gpu_layers = int(settings.get("n_gpu_layers", N_GPU_LAYERS))
    current_cpu_moe = bool(settings.get("cpu_moe", CPU_MOE))
    current_n_cpu_moe = int(settings.get("n_cpu_moe", N_CPU_MOE))
    current_moe_cache_size = int(
        settings.get(
            "moe_cache_size",
            float(settings.get("moe_cache_size_gib", MOE_CACHE_SIZE / (1024**3)))
            * (1024**3),
        )
    )
    current_moe_cache_cpu_share = float(
        settings.get("moe_cache_cpu_share", MOE_CACHE_CPU_SHARE)
    )
    current_type_k = str(settings.get("type_k", TYPE_K))
    current_type_v = str(settings.get("type_v", TYPE_V))
    history_path = Path(profile_path) if profile_path is not None else _DEFAULT_PROFILE_PATH

    architecture_match = re.search(
        r"\bgeneral\.architecture\b[^\n=]*=\s*['\"]?([A-Za-z0-9_.-]+)",
        log_text,
        re.IGNORECASE,
    )
    if architecture_match is None:
        # Some llama.cpp builds print the normalized architecture summary
        # without repeating the original GGUF metadata key. Accept any
        # architecture token here (LFM, Nanbeige, Qwen, and future families)
        # rather than maintaining a model-name allowlist.
        architecture_match = re.search(
            r"\bprint_info:\s*arch\s*=\s*['\"]?([A-Za-z0-9_.-]+)",
            log_text,
            re.IGNORECASE,
        )
    architecture = (
        architecture_match.group(1) if architecture_match
        else str(gguf_info.get("architecture") or "") or None
    )
    architecture_lower = architecture.lower() if architecture else ""

    expert_counts = [
        int(value) for value in re.findall(
            r"\b(?:expert_count|num_experts|n_expert|n_routed_experts|"
            r"n_local_experts)\b[^\n=]*=\s*(\d+)",
            log_text,
            re.IGNORECASE,
        )
    ]
    expert_used = _last_int(
        log_text,
        r"\b(?:expert_used_count|n_expert_used)\b[^\n=]*=\s*(\d+)",
    )
    if expert_used is None:
        expert_used = _as_positive_int(gguf_info.get("expert_used_count"))
    expert_count = max(expert_counts) if expert_counts else _as_positive_int(
        gguf_info.get("expert_count")
    )

    moe_matches = re.findall(
        r"CUDA(\d+) MoE cache size\s*=\s*([\d.]+)\s*MiB\s+for\s+"
        r"([\d.]+)\s*MiB of host experts",
        log_text,
        re.IGNORECASE,
    )
    moe_cache_by_device: dict[str, float] = {}
    host_experts_by_device: dict[str, float] = {}
    for device, cache_value, host_value in moe_matches:
        moe_cache_by_device[device] = max(
            moe_cache_by_device.get(device, 0.0), float(cache_value)
        )
        host_experts_by_device[device] = max(
            host_experts_by_device.get(device, 0.0), float(host_value)
        )
    measured_moe_cache_mib = sum(moe_cache_by_device.values())
    host_experts_mib = sum(host_experts_by_device.values())
    host_experts_reported = bool(moe_matches)

    # A metadata field that exists with value 0 is not MoE evidence. Some
    # dense/hybrid Qwen builds expose expert_count/n_expert as zero. Require
    # either an explicitly MoE architecture, a positive expert count, a
    # positive activated-expert count, or an actual runtime MoE-cache record.
    known_moe = (
        "moe" in architecture_lower
        or architecture_lower in {"mixtral", "deepseek2", "deepseek3", "jamba", "grok"}
        or (expert_count is not None and expert_count > 0)
        or (expert_used is not None and expert_used > 0)
        or bool(moe_matches)
    )
    if known_moe:
        has_moe: bool | None = True
    elif isinstance(gguf_info.get("is_moe"), bool):
        has_moe = bool(gguf_info["is_moe"])
    elif architecture:
        has_moe = False
    else:
        has_moe = None

    block_count = _last_int(
        log_text,
        r"\b(?:[A-Za-z0-9_.-]+\.)?block_count\b[^\n=]*=\s*(\d+)",
    )
    if block_count is None:
        block_count = _as_positive_int(gguf_info.get("block_count"))
    physical_layers = _last_int(log_text, r"offloaded\s+\d+/(\d+)\s+layers")
    loaded_physical_layers = _last_int(log_text, r"offloaded\s+(\d+)/(?:\d+)\s+layers")
    repeating_layers_loaded = _last_int(
        log_text, r"offloading\s+(\d+)\s+repeating\s+layers\s+to\s+GPU"
    )
    model_params = _model_parameter_label(log_text) or (
        str(gguf_info.get("parameter_count_label") or "") or None
    )
    # GGUF n_ctx_train is the hard application maximum. Runtime log context
    # values are used only to measure the allocated KV cache, never as a limit
    # or as a substitute for missing GGUF metadata.

    free_vram, total_vram, device_name = _device_info(log_text)
    assumed_vram_gib = settings.get("gpu_vram_gib")
    total_vram_is_assumed = False
    if total_vram is None and assumed_vram_gib is not None:
        try:
            assumed_vram_value = float(assumed_vram_gib)
        except (TypeError, ValueError):
            assumed_vram_value = 0.0
        if assumed_vram_value > 0:
            total_vram = assumed_vram_value * 1024
            device_name = device_name or "manual VRAM baseline"
            total_vram_is_assumed = True

    gpu_model_mib = _max_per_cuda_device(
        log_text,
        r"CUDA(\d+) model buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    cpu_mapped_mib = _sum_mib(
        log_text,
        r"CPU_Mapped model buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    kv_measured_mib = _max_per_cuda_device(
        log_text,
        r"CUDA(\d+) KV buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    kv_cache_allocations = _parse_kv_cache_allocations(log_text)
    # Each llama_kv_cache summary is a distinct allocation (for example the
    # main model plus an MTP/draft cache). Sum all summaries even when a CUDA
    # aggregate line is also present: that line may describe only the primary
    # cache and otherwise undercounts the total allocation.
    if kv_cache_allocations:
        kv_measured_mib = sum(
            item["total_mib"] for item in kv_cache_allocations
        )
    rotation_mib = _max_per_cuda_device(
        log_text,
        r"CUDA(\d+) rotation buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    recurrent_mib = _max_per_cuda_device(
        log_text,
        r"CUDA(\d+) (?:RS|recurrent(?: state)?) buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    compute_mib = _max_per_cuda_device(
        log_text,
        r"CUDA(\d+) compute buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    output_mib = _max_per_cuda_device(
        log_text,
        r"CUDA(\d+) output buffer size\s*=\s*([\d.]+)\s*MiB",
    )
    other_gpu_mib = rotation_mib + recurrent_mib + compute_mib + output_mib

    measured_context = _last_int(log_text, r"llama_context:\s+n_ctx_seq\s*=\s*(\d+)")
    if measured_context is None:
        measured_context = _last_int(log_text, r"llama_context:\s+n_ctx\s*=\s*(\d+)")
    if measured_context is None and kv_cache_allocations:
        measured_context = max(
            item["cells"] for item in kv_cache_allocations
        )

    # Per-cache cell counts are useful only when they represent the same
    # sequence context. Hybrid/SWA models can have bounded caches whose cell
    # count is intentionally smaller than n_ctx_seq; scaling those caches to
    # the full context would overestimate their memory. Use per-cache slopes
    # only when every allocation is aligned with the measured sequence context.
    kv_projection_details: list[dict[str, Any]] = []
    allocation_cells = [
        int(item.get("cells") or 0) for item in kv_cache_allocations
    ]
    per_cache_cells_aligned = bool(
        kv_cache_allocations
        and measured_context is not None
        and measured_context > 0
        and all(cells == measured_context for cells in allocation_cells)
    )
    if per_cache_cells_aligned and current_n_ctx > 0:
        for index, allocation in enumerate(kv_cache_allocations, start=1):
            cells = int(allocation["cells"])
            total_mib = float(allocation.get("total_mib") or 0.0)
            rate = total_mib / cells
            kv_projection_details.append({
                "allocation": index,
                "cells": cells,
                "measured_mib": round(total_mib, 2),
                "mib_per_cell": round(rate, 10),
                "projected_mib": round(rate * current_n_ctx, 2),
                "layers": allocation.get("layers"),
                "type_k": allocation.get("type_k"),
                "type_v": allocation.get("type_v"),
            })
        target_kv_mib = sum(item["projected_mib"] for item in kv_projection_details)
        kv_per_token = target_kv_mib / current_n_ctx
        kv_projection_method = "sum_of_aligned_per_cache_cell_projections"
    else:
        kv_per_token = (
            kv_measured_mib / measured_context
            if kv_measured_mib > 0 and measured_context else None
        )
        target_kv_mib = kv_per_token * current_n_ctx if kv_per_token is not None else None
        kv_projection_method = (
            "aggregate_kv_due_to_mixed_cache_cell_counts"
            if kv_cache_allocations and kv_per_token is not None
            else "aggregate_kv_over_measured_context" if kv_per_token is not None else None
        )
        if kv_cache_allocations:
            kv_projection_details = [
                {
                    "allocation": index,
                    "cells": int(item.get("cells") or 0),
                    "measured_mib": round(float(item.get("total_mib") or 0.0), 2),
                    "layers": item.get("layers"),
                    "type_k": item.get("type_k"),
                    "type_v": item.get("type_v"),
                    "projection_note": (
                        "Kept within aggregate measured-context projection because this cache's "
                        "cell count does not equal the measured sequence context."
                    ),
                }
                for index, item in enumerate(kv_cache_allocations, start=1)
            ]

    total_gpu_requirement_mib = (
        gpu_model_mib + measured_moe_cache_mib + target_kv_mib + other_gpu_mib
        if target_kv_mib is not None else None
    )
    physical_headroom_mib = (
        total_vram - total_gpu_requirement_mib - VRAM_SAFETY_MARGIN_MIB
        if total_vram is not None and total_gpu_requirement_mib is not None else None
    )
    live_headroom_mib = (
        free_vram - total_gpu_requirement_mib - VRAM_SAFETY_MARGIN_MIB
        if free_vram is not None and free_vram > 0 and total_gpu_requirement_mib is not None
        else None
    )
    effective_type_k = sorted({item["type_k"] for item in kv_cache_allocations})
    effective_type_v = sorted({item["type_v"] for item in kv_cache_allocations})
    effective_type_k = [value for value in effective_type_k if value]
    effective_type_v = [value for value in effective_type_v if value]
    type_k_matches = (
        effective_type_k == [current_type_k.lower()]
        if effective_type_k else None
    )
    type_v_matches = (
        effective_type_v == [current_type_v.lower()]
        if effective_type_v else None
    )
    if len(effective_type_k) == 1:
        profile_identity_settings["effective_type_k"] = effective_type_k
        # When the runtime reports one effective type, use it as the canonical
        # profile setting. This keeps calibration reusable after Apply suggestion
        # changes the requested setting to the observed runtime behavior.
        profile_identity_settings["type_k"] = effective_type_k[0]
    if len(effective_type_v) == 1:
        profile_identity_settings["effective_type_v"] = effective_type_v
        profile_identity_settings["type_v"] = effective_type_v[0]
    # When llama.cpp reports one unambiguous effective cache type that differs
    # from the requested value, carry that observed value into the suggested
    # editable settings. The user can still override it before reloading.
    if len(effective_type_k) == 1:
        recommendation_settings["type_k"] = effective_type_k[0]
    if len(effective_type_v) == 1:
        recommendation_settings["type_v"] = effective_type_v[0]
    load_succeeded = bool(settings.get("load_succeeded", True))
    report: dict[str, Any] = {
        "model_path": os.fspath(model_path) if model_path is not None else None,
        "load_succeeded": load_succeeded,
        "model": {
            "architecture": architecture,
            "file_fingerprint": (
                str(settings.get("model_fingerprint")).lower()
                if len(str(settings.get("model_fingerprint") or "")) == 64
                and all(char in "0123456789abcdef" for char in str(settings.get("model_fingerprint")).lower())
                else None
            ),
            "file_size_bytes": (
                int(settings["model_file_size"])
                if settings.get("model_file_size") is not None else None
            ),
            "model_type": "moe" if has_moe is True else "dense" if has_moe is False else "unknown",
            "model_parameter_label": model_params,
            "block_count": block_count,
            "moe_layer_count": (
                gguf_info.get("moe_layer_count")
                if gguf_info.get("moe_layer_count") is not None
                else block_count if architecture_lower == "qwen35moe" else None
            ),
            "moe_layer_count_source": (
                gguf_info.get("moe_layer_count_source")
                or ("GGUF block_count (verified for qwen35moe)"
                    if architecture_lower == "qwen35moe" and block_count is not None else None)
            ),
            "expert_count": expert_count,
            "expert_used_count": expert_used,
            "training_context_length": training_context_limit,
            "quantization": gguf_info.get("quantization"),
            "is_hybrid": bool(gguf_info.get("is_hybrid", False)),
            "mtp_detected": bool(gguf_info.get("mtp_detected", False)),
            "recurrent_layer_count": gguf_info.get("recurrent_layer_count"),
            "full_attention_layer_count": gguf_info.get("full_attention_layer_count"),
            "full_attention_interval": gguf_info.get("full_attention_interval"),
            "attention_head_count": gguf_info.get("attention_head_count"),
            "attention_head_count_kv": gguf_info.get("attention_head_count_kv"),
            "embedding_length": gguf_info.get("embedding_length"),
            "expert_ffn_length": gguf_info.get("expert_ffn_length"),
            "ssm_metadata": gguf_info.get("ssm_metadata", {}),
        },
        "hardware": {
            "gpu_name": device_name,
            "total_vram_mib": round(total_vram, 2) if total_vram is not None else None,
            "free_vram_before_load_mib": round(free_vram, 2) if free_vram is not None else None,
            "vram_is_assumed": total_vram_is_assumed,
        },
        "allocation": {
            "gpu_model_mib": round(gpu_model_mib, 2),
            # A missing MoE-cache log line is not evidence of zero host
            # experts. Keep that distinction explicit in the GUI report.
            "host_experts_mib": round(host_experts_mib, 2) if host_experts_reported else None,
            "cpu_mapped_model_mib": round(cpu_mapped_mib, 2),
            "model_weight_buffers_total_mib": round(gpu_model_mib + cpu_mapped_mib, 2),
            "moe_cache_mib": round(measured_moe_cache_mib, 2),
            "kv_cache_mib": round(kv_measured_mib, 2),
            "kv_cache_k_mib": round(sum(item["k_mib"] for item in kv_cache_allocations), 2) if kv_cache_allocations else None,
            "kv_cache_v_mib": round(sum(item["v_mib"] for item in kv_cache_allocations), 2) if kv_cache_allocations else None,
            "kv_cache_type_k": sorted({item["type_k"] for item in kv_cache_allocations}) if kv_cache_allocations else [],
            "kv_cache_type_v": sorted({item["type_v"] for item in kv_cache_allocations}) if kv_cache_allocations else [],
            "kv_cache_at_fixed_context_mib": round(target_kv_mib, 2) if target_kv_mib is not None else None,
            "kv_cache_mib_per_token": round(kv_per_token, 10) if kv_per_token is not None else None,
            "kv_projection_method": kv_projection_method,
            "kv_projection_details": kv_projection_details,
            "other_gpu_buffers_mib": round(other_gpu_mib, 2),
            "required_gpu_mib": round(total_gpu_requirement_mib, 2) if total_gpu_requirement_mib is not None else None,
            "safety_margin_mib": float(VRAM_SAFETY_MARGIN_MIB),
            "physical_headroom_mib": round(physical_headroom_mib, 2) if physical_headroom_mib is not None else None,
            "live_headroom_mib": round(live_headroom_mib, 2) if live_headroom_mib is not None else None,
            "fits_with_safety_margin": (
                physical_headroom_mib is not None
                and physical_headroom_mib >= 0
                and (live_headroom_mib is None or live_headroom_mib >= 0)
            ),
            "measured_context": measured_context,
            "configured_context": current_n_ctx,
            "repeating_layers_loaded": repeating_layers_loaded,
            "physical_layers_loaded": loaded_physical_layers,
            "physical_layers_total": physical_layers,
            "all_physical_layers_on_gpu": (
                loaded_physical_layers is not None
                and physical_layers is not None
                and loaded_physical_layers >= physical_layers
            ),
            "kv_cache_allocations": [
                {key: value for key, value in item.items() if key != "source_line"}
                for item in kv_cache_allocations
            ],
        },
        "current_settings": _recommended_settings_payload(
            settings,
            total_vram_mib=total_vram,
        ),
        "kv_cache_setting_validation": {
            "requested_type_k": current_type_k,
            "actual_type_k": effective_type_k,
            "type_k_matches": type_k_matches,
            "requested_type_v": current_type_v,
            "actual_type_v": effective_type_v,
            "type_v_matches": type_v_matches,
            "has_mixed_cache_types": len(effective_type_k) > 1 or len(effective_type_v) > 1,
        },
        "recommended_settings": None,
        "recommendation_available": False,
        "recommendation_status": "incomplete",
        "recommendation_reason": None,
    }

    identity = _profile_identity(
        architecture=architecture,
        model_params=model_params,
        block_count=block_count,
        expert_count=expert_count,
        device_name=device_name,
        total_vram=total_vram,
        model_path=model_path,
        runtime_settings=profile_identity_settings,
    )

    print("\n" + "=" * 76)
    print("LLAMA.CPP LOAD ANALYSIS — MEASURED VRAM ALLOCATION")
    print("Dense context suggestions use measured KV and GPU-buffer growth; settings are NOT changed automatically.")
    print("=" * 76)
    print(f"Architecture: {architecture or 'not reported'}")
    print(f"Model type: {'MoE' if has_moe else 'dense' if has_moe is False else 'unknown'}")
    if expert_count is not None and expert_count > 0:
        print(f"Experts per MoE layer (metadata): {expert_count}")
    if expert_used is not None and expert_used > 0:
        print(f"Experts activated per token (metadata): {expert_used}")
    print(f"GGUF repeating block_count: {block_count if block_count is not None else 'unknown'}")
    print(f"Repeating layers currently on GPU: {repeating_layers_loaded if repeating_layers_loaded is not None else 'unknown'}")
    if physical_layers is not None and loaded_physical_layers is not None:
        print(f"Physical layers currently on GPU: {loaded_physical_layers}/{physical_layers}")
    print(f"GPU: {device_name or 'unknown'}")
    if total_vram is not None:
        source = " (assumed from setup panel)" if total_vram_is_assumed else ""
        print(f"Total VRAM{source}: {total_vram:,.2f} MiB")
    else:
        print("Total VRAM: unavailable")
    print(f"Free VRAM before loading: {free_vram:,.2f} MiB" if free_vram is not None else "Free VRAM before loading: unavailable")
    print(f"GPU model buffer (already GPU-resident weights): {gpu_model_mib:,.2f} MiB")
    if has_moe is True:
        if host_experts_reported:
            print(f"Host expert weights (explicit MoE-cache log; system RAM): {host_experts_mib:,.2f} MiB")
        else:
            print("Host expert weights: not separately reported by this llama.cpp build (not equivalent to 0 MiB)")
        print(f"Measured GPU MoE cache (counted once): {measured_moe_cache_mib:,.2f} MiB")
    else:
        print("MoE expert allocation: not applicable to this dense/hybrid model")
    print(f"CPU-mapped model buffers (system RAM): {cpu_mapped_mib:,.2f} MiB")
    if gpu_model_mib > 0 and cpu_mapped_mib > 0:
        print(
            "Combined GPU + CPU-mapped model buffers (same model weights, placement split): "
            f"{gpu_model_mib + cpu_mapped_mib:,.2f} MiB"
        )
    print(f"Measured KV cache at load: {kv_measured_mib:,.2f} MiB")
    print(f"Measured sequence context: {measured_context if measured_context is not None else 'unknown'}")
    print(f"Fixed configured context: {current_n_ctx:,} tokens")
    if target_kv_mib is not None:
        print(f"Estimated KV cache at fixed context: {target_kv_mib:,.2f} MiB")
        print(f"KV projection method: {kv_projection_method}")
    print(
        "Other GPU buffers: "
        f"rotation {rotation_mib:,.2f} + recurrent/RS {recurrent_mib:,.2f} + "
        f"compute {compute_mib:,.2f} + output {output_mib:,.2f} = "
        f"{other_gpu_mib:,.2f} MiB"
    )
    print(f"VRAM safety margin: {VRAM_SAFETY_MARGIN_MIB:,.2f} MiB")
    print(
        f"Current config: N_GPU_LAYERS={current_n_gpu_layers}, "
        f"CPU_MOE (force all MoE layers to CPU)={current_cpu_moe}, "
        f"N_CPU_MOE (partial offload count)={current_n_cpu_moe}"
    )

    if not load_succeeded:
        reason = (
            "The llama.cpp initialization attempt did not complete successfully. "
            "Its partial allocations are shown for diagnostics but are not used to "
            "calibrate or recommend the next configuration. Correct the load error "
            "or choose parameters manually, then load again."
        )
        report["recommendation_status"] = "load_failed"
        report["recommendation_reason"] = reason
        print("\n[RECOMMENDATION]")
        print(reason)
        print("No runtime profile was updated from this unsuccessful load.")
        print("=" * 76)
        return report

    required_fields = {
        "total VRAM": total_vram,
        "GPU model buffer": gpu_model_mib if gpu_model_mib > 0 else None,
        "fixed-context KV estimate": target_kv_mib,
    }
    missing = [name for name, value in required_fields.items() if value is None]
    if missing:
        print("\n[RECOMMENDATION]")
        print("Unavailable: missing " + ", ".join(missing))
        print("=" * 76)
        report["recommendation_status"] = "incomplete"
        report["recommendation_reason"] = "Missing measurements: " + ", ".join(missing)
        return report

    current_sample = {
        "n_cpu_moe": int(current_n_cpu_moe),
        "n_gpu_layers": int(current_n_gpu_layers),
        "context": int(current_n_ctx),
        "measured_context": int(measured_context) if measured_context is not None else None,
        "load_succeeded": load_succeeded,
        "cpu_moe": bool(current_cpu_moe),
        "gpu_model_mib": round(gpu_model_mib, 2),
        "host_experts_mib": round(host_experts_mib, 2),
        "host_experts_reported": host_experts_reported,
        "cpu_mapped_mib": round(cpu_mapped_mib, 2),
        "model_weight_buffers_total_mib": round(gpu_model_mib + cpu_mapped_mib, 2),
        "moe_cache_mib": round(measured_moe_cache_mib, 2),
        "kv_mib": round(target_kv_mib, 2),
        "other_gpu_mib": round(other_gpu_mib, 2),
        "free_before_mib": round(free_vram, 2) if free_vram is not None else None,
        "total_vram_mib": round(total_vram, 2),
        "moe_cache_size": int(current_moe_cache_size),
        "moe_cache_cpu_share": float(current_moe_cache_cpu_share),
        "kv_mib_per_token": round(kv_per_token, 10) if kv_per_token is not None else None,
        "kv_projection_method": kv_projection_method,
        "kv_cache_allocations": [
            {key: value for key, value in item.items() if key != "source_line"}
            for item in kv_cache_allocations
        ],
    }
    current_required_mib = _gpu_requirement(current_sample)
    current_physical_headroom = total_vram - current_required_mib - VRAM_SAFETY_MARGIN_MIB
    current_live_headroom = (
        free_vram - current_required_mib - VRAM_SAFETY_MARGIN_MIB
        if free_vram is not None and free_vram > 0 else None
    )

    print("\n[CURRENT CONFIGURATION FIT]")
    print(f"Measured GPU requirement (model + MoE cache + KV + other): {current_required_mib:,.2f} MiB")
    print(f"Physical VRAM headroom after safety margin: {current_physical_headroom:,.2f} MiB")
    if current_live_headroom is not None:
        print(f"Observed free-VRAM headroom after safety margin: {current_live_headroom:,.2f} MiB")
    else:
        print("Observed free-VRAM headroom: unavailable/zero at model-load start; use physical total for a clean restart estimate")

    context = SimpleNamespace(**locals())
    if context.has_moe is not True:
        return _recommend_dense_model(context)
    return _recommend_moe_model(context)
