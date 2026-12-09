"""Normalize settings and build the JSON-safe recommendation payload."""

from __future__ import annotations

from typing import Any

from ..config import (
    CPU_MOE,
    FLASH_ATTN,
    KV_UNIFIED,
    MOE_CACHE_CPU_SHARE,
    MOE_CACHE_SIZE,
    N_CPU_MOE,
    N_GPU_LAYERS,
    OFFLOAD_KQV,
    TYPE_K,
    TYPE_V,
)

def _format_gpu_layers(value: int) -> str:
    return "-1" if value < 0 else str(value)


def _as_positive_int(value: Any) -> int | None:
    """Convert a positive integer-like metadata value; retain unknown as None."""
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def _recommended_settings_payload(
    current: dict[str, Any],
    *,
    total_vram_mib: float | None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build JSON-safe GUI settings from current values plus measured overrides."""
    payload = {
        "gpu_vram_gib": (
            round(float(total_vram_mib) / 1024, 3)
            if total_vram_mib is not None
            else float(current.get("gpu_vram_gib", 16.0))
        ),
        "n_ctx": int(current["n_ctx"]),
        "n_gpu_layers": int(current.get("n_gpu_layers", N_GPU_LAYERS)),
        "type_k": str(current.get("type_k", TYPE_K)),
        "type_v": str(current.get("type_v", TYPE_V)),
        "kv_unified": bool(current.get("kv_unified", KV_UNIFIED)),
        "offload_kqv": bool(current.get("offload_kqv", OFFLOAD_KQV)),
        "flash_attn": bool(current.get("flash_attn", FLASH_ATTN)),
        "cpu_moe": bool(current.get("cpu_moe", CPU_MOE)),
        "n_cpu_moe": int(current.get("n_cpu_moe", N_CPU_MOE)),
        "moe_cache_size_gib": float(
            current.get(
                "moe_cache_size_gib",
                int(current.get("moe_cache_size", MOE_CACHE_SIZE)) / (1024**3),
            )
        ),
        "moe_cache_cpu_share": float(
            current.get("moe_cache_cpu_share", MOE_CACHE_CPU_SHARE)
        ),
        "enable_speculative_mtp": bool(current.get("enable_speculative_mtp", False)),
        "mtp_draft_n_max": int(current.get("mtp_draft_n_max", 0)),
        "mtp_draft_p_min": float(current.get("mtp_draft_p_min", 0.0)),
    }
    if overrides:
        payload.update(overrides)
    context_limit = int(current["training_context_length"])
    selected_context = int(payload["n_ctx"])
    if selected_context < 256:
        raise ValueError("N_CTX must be at least 256 tokens.")
    if selected_context > context_limit:
        raise ValueError(
            f"Recommended N_CTX ({selected_context:,}) exceeds GGUF n_ctx_train "
            f"({context_limit:,})."
        )
    if not payload["enable_speculative_mtp"]:
        payload["mtp_draft_n_max"] = 0
        payload["mtp_draft_p_min"] = 0.0
    return payload
