"""KV-cache and first-load GPU placement estimates derived from GGUF metadata."""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..config import VRAM_SAFETY_MARGIN_MIB
from .metadata import _as_int


_INITIAL_VRAM_GIB = 16.0
_INITIAL_CONTEXT_TOKENS = 16_384
_INITIAL_RUNTIME_BUFFER_MIB = 1_536  # compute buffers and llama.cpp runtime overhead
_INITIAL_SAFETY_MARGIN_MIB = VRAM_SAFETY_MARGIN_MIB


def _quantized_cache_bytes_per_value(cache_type: str) -> float:
    """Return approximate storage bytes per KV element for a llama cache type."""
    normalized = str(cache_type).strip().lower()
    block_formats = {
        "q4_0": (18, 32),
        "q4_1": (20, 32),
        "q5_0": (22, 32),
        "q5_1": (24, 32),
        "q8_0": (34, 32),
        "q8_1": (36, 32),
        "q4_k": (144, 256),
        "q5_k": (176, 256),
        "q6_k": (210, 256),
    }
    if normalized in block_formats:
        block_bytes, block_values = block_formats[normalized]
        return block_bytes / block_values
    return {
        "f16": 2.0,
        "bf16": 2.0,
        "f32": 4.0,
    }.get(normalized, 34 / 32)  # Unknown types use the default q8_0 estimate.

def _estimate_kv_cache_mib(
    *,
    n_ctx: int,
    block_count: int | None,
    full_attention_layer_count: int | None,
    full_attention_interval: int | None,
    attention_head_count: int | None,
    attention_head_count_kv: int | None,
    embedding_length: int | None,
    key_length: int | None,
    value_length: int | None,
    type_k: str = "q8_0",
    type_v: str = "q8_0",
) -> float | None:
    """Estimate KV cache from GGUF attention geometry and the selected context."""
    kv_heads = attention_head_count_kv or attention_head_count
    if not kv_heads or kv_heads <= 0:
        return None

    if key_length is None or key_length <= 0:
        if not embedding_length or not attention_head_count:
            return None
        if embedding_length % attention_head_count:
            return None
        key_length = embedding_length // attention_head_count
    if value_length is None or value_length <= 0:
        value_length = key_length

    # Hybrid/recurrent architectures only allocate the conventional attention
    # KV cache for full-attention layers. Otherwise every transformer block is
    # used as the conservative layer count.
    kv_layers = full_attention_layer_count
    if not kv_layers and block_count and full_attention_interval and full_attention_interval > 1:
        kv_layers = math.ceil(block_count / full_attention_interval)
    kv_layers = kv_layers or block_count
    if not kv_layers or kv_layers <= 0:
        return None

    key_bytes = kv_heads * key_length * _quantized_cache_bytes_per_value(type_k)
    value_bytes = kv_heads * value_length * _quantized_cache_bytes_per_value(type_v)
    return (n_ctx * kv_layers * (key_bytes + value_bytes)) / (1024**2)

def _file_size_gpu_guess(
    *,
    file_size_bytes: int,
    block_count: int | None,
    is_moe: bool,
    moe_layer_count: int | None,
    moe_layer_count_source: str | None,
    n_ctx: int,
    full_attention_layer_count: int | None = None,
    full_attention_interval: int | None = None,
    attention_head_count: int | None = None,
    attention_head_count_kv: int | None = None,
    embedding_length: int | None = None,
    key_length: int | None = None,
    value_length: int | None = None,
    gpu_vram_gib: float = _INITIAL_VRAM_GIB,
) -> dict[str, Any]:
    """Estimate first-load placement from GGUF bytes plus context-dependent KV.

    A MoE model whose complete file, estimated KV cache, runtime buffers, and
    safety reserve fit remains fully GPU-resident. Partial expert offload is
    suggested only when the combined estimate exceeds the available VRAM.
    """
    file_size_mib = file_size_bytes / (1024**2)
    assumed_vram_mib = float(gpu_vram_gib) * 1024
    if not math.isfinite(assumed_vram_mib) or assumed_vram_mib <= 0:
        raise ValueError("gpu_vram_gib must be a positive finite value.")
    kv_attention_layers = full_attention_layer_count
    if not kv_attention_layers and block_count and full_attention_interval and full_attention_interval > 1:
        kv_attention_layers = math.ceil(block_count / full_attention_interval)
    kv_attention_layers = kv_attention_layers or block_count
    kv_cache_mib = _estimate_kv_cache_mib(
        n_ctx=n_ctx,
        block_count=block_count,
        full_attention_layer_count=full_attention_layer_count,
        full_attention_interval=full_attention_interval,
        attention_head_count=attention_head_count,
        attention_head_count_kv=attention_head_count_kv,
        embedding_length=embedding_length,
        key_length=key_length,
        value_length=value_length,
    )
    # When metadata is incomplete, retain a conservative 1 GiB KV/context
    # allowance instead of treating the KV cache as zero.
    context_runtime_mib = (
        (kv_cache_mib if kv_cache_mib is not None else 1024.0)
        + _INITIAL_RUNTIME_BUFFER_MIB
    )
    required_total_mib = file_size_mib + context_runtime_mib
    weight_budget_mib = max(
        0.0,
        assumed_vram_mib
        - _INITIAL_SAFETY_MARGIN_MIB
        - context_runtime_mib,
    )
    all_file_bytes_fit = required_total_mib + _INITIAL_SAFETY_MARGIN_MIB <= assumed_vram_mib

    if is_moe:
        if all_file_bytes_fit:
            suggested_n_cpu_moe = 0
            offload_basis = "all MoE expert weights fit with the estimated context and safety reserve"
            confidence = "medium"
            offload_fraction: float | None = 0.0
        elif moe_layer_count is not None and moe_layer_count > 0:
            suggested_n_cpu_moe = min(
                moe_layer_count,
                max(1, math.ceil(moe_layer_count * 0.75)),
            )
            offload_basis = (
                f"75% of {moe_layer_count} detected MoE layers "
                f"(source: {moe_layer_count_source or 'GGUF/tensor metadata'})"
            )
            confidence = "low"
            offload_fraction = 0.75
        else:
            suggested_n_cpu_moe = 20
            offload_basis = (
                "MoE is confirmed but no reliable MoE layer count is available; "
                "using the 20-layer minimum starting heuristic"
            )
            confidence = "very_low"
            offload_fraction = None

        size_assessment = (
            f"GGUF weights plus estimated context/runtime use {required_total_mib / 1024:.2f} GiB "
            f"of {assumed_vram_mib / 1024:.2f} GiB VRAM before the "
            f"{_INITIAL_SAFETY_MARGIN_MIB} MiB safety reserve."
            if all_file_bytes_fit else
            f"GGUF weights plus estimated context/runtime use {required_total_mib / 1024:.2f} GiB "
            f"of {assumed_vram_mib / 1024:.2f} GiB VRAM before the safety reserve; "
            "all expert weights are unlikely to fit."
        )
        return {
            "method": "GGUF file size + metadata-derived KV cache + runtime/safety reserve",
            "confidence": confidence,
            "model_file_mib": round(file_size_mib, 2),
            "context_tokens": n_ctx,
            "kv_attention_layers_used": kv_attention_layers,
            "estimated_kv_cache_mib": (
                round(kv_cache_mib, 2) if kv_cache_mib is not None else None
            ),
            "context_runtime_allowance_mib": round(context_runtime_mib, 2),
            "estimated_total_requirement_mib": round(required_total_mib, 2),
            "assumed_vram_gib": round(assumed_vram_mib / 1024, 2),
            "runtime_buffer_mib": _INITIAL_RUNTIME_BUFFER_MIB,
            "safety_margin_mib": _INITIAL_SAFETY_MARGIN_MIB,
            "estimated_gpu_weight_budget_mib": round(weight_budget_mib, 2),
            "all_file_weights_may_fit": all_file_bytes_fit,
            "suggested_n_gpu_layers": -1,
            "suggested_cpu_moe": False,
            "suggested_n_cpu_moe": suggested_n_cpu_moe,
            "moe_layer_count": moe_layer_count,
            "moe_layer_count_source": moe_layer_count_source,
            "moe_offload_fraction": offload_fraction,
            "note": (
                f"{size_assessment} Initial placement: N_GPU_LAYERS=-1, "
                f"CPU_MOE=False, N_CPU_MOE={suggested_n_cpu_moe}; {offload_basis}. "
                "CPU_MOE remains OFF because it forces every MoE layer onto the CPU. "
                "Measured llama.cpp allocations guide later reload recommendations."
            ),
        }

    if all_file_bytes_fit:
        suggested_layers = -1
        note = (
            "The GGUF file plus estimated KV cache and runtime buffers fits the rough GPU budget. "
            "Start with all layers on GPU; measured llama.cpp allocations will refine this."
        )
    elif block_count and file_size_mib > 0:
        estimated_fraction = min(1.0, weight_budget_mib / file_size_mib)
        suggested_layers = max(
            0,
            min(block_count, int(math.floor(block_count * estimated_fraction))),
        )
        note = (
            "The combined file-size/context estimate exceeds VRAM. GPU-layer count is scaled "
            "against the remaining weight budget; layer sizes are not uniform."
        )
    else:
        suggested_layers = -1
        note = (
            "The combined estimate exceeds VRAM, but block_count is missing. "
            "The file size alone cannot estimate N_GPU_LAYERS."
        )

    return {
        "method": "GGUF file size + metadata-derived KV cache + runtime/safety reserve",
        "confidence": "medium" if kv_cache_mib is not None else "low",
        "model_file_mib": round(file_size_mib, 2),
        "context_tokens": n_ctx,
        "kv_attention_layers_used": kv_attention_layers,
        "estimated_kv_cache_mib": round(kv_cache_mib, 2) if kv_cache_mib is not None else None,
        "context_runtime_allowance_mib": round(context_runtime_mib, 2),
        "estimated_total_requirement_mib": round(required_total_mib, 2),
        "assumed_vram_gib": round(assumed_vram_mib / 1024, 2),
        "runtime_buffer_mib": _INITIAL_RUNTIME_BUFFER_MIB,
        "safety_margin_mib": _INITIAL_SAFETY_MARGIN_MIB,
        "estimated_gpu_weight_budget_mib": round(weight_budget_mib, 2),
        "all_file_weights_may_fit": all_file_bytes_fit,
        "suggested_n_gpu_layers": suggested_layers,
        "suggested_cpu_moe": False,
        "suggested_n_cpu_moe": 0,
        "moe_layer_count": None,
        "moe_layer_count_source": None,
        "moe_offload_fraction": None,
        "note": note,
    }

def estimate_placement_for_context(
    model_info: Mapping[str, Any],
    *,
    n_ctx: int,
    gpu_vram_gib: float,
) -> dict[str, Any]:
    """Recalculate first-load layer placement for a user-selected context.

    The same GGUF metadata estimator used by initial inspection is rerun with
    the manually selected context and VRAM budget. This is intentionally a
    pre-load estimate; successful llama.cpp allocation measurements refine
    later recommendations.
    """
    file_size_bytes = _as_int(model_info.get("model_file_size_bytes"))
    context_limit = _as_int(model_info.get("training_context_length"))
    selected_context = _as_int(n_ctx)
    if file_size_bytes is None or file_size_bytes <= 0:
        raise ValueError("Valid GGUF file size is required for placement recalculation.")
    if context_limit is None or selected_context is None or not 256 <= selected_context <= context_limit:
        raise ValueError("Selected N_CTX must be within the GGUF n_ctx_train limit.")

    return _file_size_gpu_guess(
        file_size_bytes=file_size_bytes,
        block_count=_as_int(model_info.get("block_count")),
        is_moe=bool(model_info.get("is_moe")),
        moe_layer_count=_as_int(model_info.get("moe_layer_count")),
        moe_layer_count_source=(
            str(model_info.get("moe_layer_count_source"))
            if model_info.get("moe_layer_count_source") else None
        ),
        n_ctx=selected_context,
        full_attention_layer_count=_as_int(model_info.get("full_attention_layer_count")),
        full_attention_interval=_as_int(model_info.get("full_attention_interval")),
        attention_head_count=_as_int(model_info.get("attention_head_count")),
        attention_head_count_kv=_as_int(model_info.get("attention_head_count_kv")),
        embedding_length=_as_int(model_info.get("embedding_length")),
        key_length=_as_int(model_info.get("key_length")),
        value_length=_as_int(model_info.get("value_length")),
        gpu_vram_gib=float(gpu_vram_gib),
    )
