"""Dense-model context growth and VRAM-safe context calculations."""

from __future__ import annotations

import math
from typing import Any

from ..config import VRAM_SAFETY_MARGIN_MIB
from .profiles import (
    _dense_profile_load_count,
    _load_dense_profiles,
    _record_dense_sample,
    _same_identity,
    _save_dense_profiles,
)
from .settings import _recommended_settings_payload

_CONTEXT_GROWTH_SAFETY_FACTOR = 1.10
_CONTEXT_ALIGNMENT = 256
_DENSE_TARGET_HEADROOM_AFTER_MARGIN_MIB = 512.0
_DENSE_MIN_CONTEXT_TOKENS = 256


def _dense_context_growth_rate(
    samples: list[dict[str, Any]],
    current: dict[str, Any],
) -> tuple[float | None, str, list[int]]:
    """Estimate marginal GPU memory per context token from comparable loads.

    Paired samples are compared using KV plus *all* other GPU buffers. Fixed
    allocations cancel in the delta, so a context-dependent compute-buffer
    increase is not incorrectly ignored. Without a pair, KV plus compute is
    used as a conservative single-load estimate; rotation/recurrent buffers
    are not assumed to grow linearly with context.
    """
    comparable = [
        item for item in samples
        if item.get("n_gpu_layers") == current.get("n_gpu_layers")
        and item.get("physical_layers_total") == current.get("physical_layers_total")
        and item.get("physical_layers_loaded") == current.get("physical_layers_loaded")
        and int(item.get("context", 0) or 0) > 0
    ]
    rates: list[float] = []
    for index, left in enumerate(comparable):
        for right in comparable[index + 1:]:
            left_context = int(left["context"])
            right_context = int(right["context"])
            delta_context = abs(right_context - left_context)
            if delta_context == 0:
                continue
            left_gpu = float(left["kv_mib"]) + float(left["other_gpu_mib"])
            right_gpu = float(right["kv_mib"]) + float(right["other_gpu_mib"])
            signed_context_delta = right_context - left_context
            rate = (right_gpu - left_gpu) / signed_context_delta
            if rate > 0:
                rates.append(rate)

    if rates:
        # Use the largest measured marginal growth to avoid optimistic fits.
        return max(rates), "paired_kv_plus_all_gpu_buffer_delta", sorted(
            {int(item["context"]) for item in comparable}
        )

    context = int(current.get("context", 0) or 0)
    kv_mib = float(current.get("kv_mib", 0.0))
    compute_mib = float(current.get("compute_mib", 0.0))
    if context > 0 and kv_mib + compute_mib > 0:
        return (
            (kv_mib + compute_mib) / context,
            "single_load_kv_plus_compute_estimate",
            [context],
        )
    return None, "insufficient_context_measurements", []


def _estimate_dense_context(
    *,
    current_context: int,
    current_headroom_mib: float,
    context_growth_mib_per_token: float | None,
    training_context_limit: int | None,
    minimum_context: int,
) -> tuple[int | None, dict[str, Any] | None]:
    """Estimate a VRAM-safe context without ever exceeding GGUF n_ctx_train."""
    if current_context < 256 or training_context_limit is None or training_context_limit < 256:
        return None, None

    if current_context > training_context_limit:
        raise ValueError(
            f"Current N_CTX ({current_context:,}) exceeds GGUF n_ctx_train "
            f"({training_context_limit:,}); refusing to estimate from an invalid context."
        )
    if minimum_context < 256 or minimum_context > current_context:
        raise ValueError("minimum_context must be between 256 and current_context.")

    has_growth_measurement = bool(
        context_growth_mib_per_token and context_growth_mib_per_token > 0
    )

    if not has_growth_measurement:
        return None, None

    safe_rate = float(context_growth_mib_per_token) * _CONTEXT_GROWTH_SAFETY_FACTOR
    target_headroom = _DENSE_TARGET_HEADROOM_AFTER_MARGIN_MIB
    if current_headroom_mib > target_headroom:
        additional_tokens = int(
            (current_headroom_mib - target_headroom) / safe_rate
        )
        raw_context = current_context + max(0, additional_tokens)
        direction = "increase"
    elif current_headroom_mib < target_headroom:
        required_tokens = math.ceil(
            (target_headroom - current_headroom_mib) / safe_rate
        )
        raw_context = max(minimum_context, current_context - required_tokens)
        direction = "decrease"
    else:
        raw_context = current_context
        direction = "unchanged"

    aligned_context = (raw_context // _CONTEXT_ALIGNMENT) * _CONTEXT_ALIGNMENT
    suggested_context = min(
        int(training_context_limit),
        max(minimum_context, aligned_context),
    )
    if suggested_context < current_context:
        direction = "decrease"
    elif suggested_context > current_context:
        direction = "increase"
    if suggested_context == current_context:
        return None, None

    context_delta = current_context - suggested_context
    projected_headroom = current_headroom_mib + context_delta * safe_rate
    details = {
        "method": "measured_kv_and_gpu_buffer_growth",
        "direction": direction,
        "current_context": int(current_context),
        "suggested_context": int(suggested_context),
        "training_context_limit": int(training_context_limit),
        "context_growth_mib_per_token": round(float(context_growth_mib_per_token), 8),
        "safe_context_growth_mib_per_token": round(safe_rate, 8),
        "growth_safety_factor": _CONTEXT_GROWTH_SAFETY_FACTOR,
        "current_headroom_after_vram_safety_margin_mib": round(current_headroom_mib, 2),
        "usable_headroom_after_vram_safety_margin_mib": round(current_headroom_mib, 2),
        "target_headroom_after_vram_safety_margin_mib": target_headroom,
        "projected_headroom_after_vram_safety_margin_mib": round(projected_headroom, 2),
        "minimum_context": int(minimum_context),
        "context_alignment": _CONTEXT_ALIGNMENT,
    }
    return int(suggested_context), details


def _recommend_dense_model(ctx: Any) -> dict[str, Any]:
    """Apply one model-family recommendation branch to shared load state."""
    if ctx.has_moe is not True:
        if ctx.has_moe is False:
            print("\n[ DENSE MODEL OPTIMIZATION ]")

            load_succeeded = bool(ctx.settings.get("load_succeeded", True))
            all_layers_on_gpu = (
                ctx.current_n_gpu_layers == -1
                and ctx.loaded_physical_layers is not None
                and ctx.physical_layers is not None
                and ctx.loaded_physical_layers >= ctx.physical_layers
            )
            layer_counts_available = bool(
                ctx.physical_layers and ctx.loaded_physical_layers and ctx.loaded_physical_layers > 0
            )
            full_model_mib = (
                ctx.gpu_model_mib * ctx.physical_layers / ctx.loaded_physical_layers
                if layer_counts_available
                else ctx.gpu_model_mib if all_layers_on_gpu else None
            )
            layer_cost = (
                full_model_mib / ctx.physical_layers
                if full_model_mib is not None and ctx.physical_layers
                else None
            )

            # Evaluate the complete model on the GPU even when this load used
            # a partial N_GPU_LAYERS setting. This avoids incorrectly deciding
            # that the current partial placement is the optimal placement.
            full_required_mib = (
                full_model_mib + ctx.measured_moe_cache_mib + ctx.target_kv_mib + ctx.other_gpu_mib
                if full_model_mib is not None else None
            )
            full_physical_headroom = (
                ctx.total_vram - full_required_mib - VRAM_SAFETY_MARGIN_MIB
                if full_required_mib is not None else None
            )
            full_live_headroom = (
                ctx.free_vram - full_required_mib - VRAM_SAFETY_MARGIN_MIB
                if ctx.free_vram is not None and ctx.free_vram > 0 and full_required_mib is not None
                else None
            )
            full_headroom_candidates = [
                float(value)
                for value in (full_physical_headroom, full_live_headroom)
                if value is not None
            ]
            full_headroom = min(full_headroom_candidates) if full_headroom_candidates else None

            dense_identity = {key: value for key, value in ctx.identity.items() if key != "n_ctx"}
            dense_identity.update({
                "enable_speculative_mtp": bool(ctx.settings.get("enable_speculative_mtp", False)),
                "mtp_draft_n_max": int(ctx.settings.get("mtp_draft_n_max", 0)),
                "mtp_draft_p_min": float(ctx.settings.get("mtp_draft_p_min", 0.0)),
            })
            dense_profiles = _load_dense_profiles(ctx.history_path)
            dense_sample = {
                "context": int(ctx.measured_context) if ctx.measured_context is not None else 0,
                "load_succeeded": load_succeeded,
                "n_gpu_layers": int(ctx.current_n_gpu_layers),
                "physical_layers_total": ctx.physical_layers,
                "physical_layers_loaded": ctx.loaded_physical_layers,
                "all_layers_on_gpu": bool(all_layers_on_gpu),
                "gpu_model_mib": round(ctx.gpu_model_mib, 2),
                "kv_mib": round(ctx.kv_measured_mib, 2),
                "rotation_mib": round(ctx.rotation_mib, 2),
                "recurrent_mib": round(ctx.recurrent_mib, 2),
                "compute_mib": round(ctx.compute_mib, 2),
                "output_mib": round(ctx.output_mib, 2),
                "other_gpu_mib": round(ctx.other_gpu_mib, 2),
                "kv_mib_per_token": ctx.kv_per_token,
                "kv_projection_method": ctx.kv_projection_method,
                "kv_cache_allocations": [
                    {key: value for key, value in item.items() if key != "source_line"}
                    for item in ctx.kv_cache_allocations
                ],
                "free_before_mib": round(ctx.free_vram, 2) if ctx.free_vram is not None else None,
                "total_vram_mib": round(ctx.total_vram, 2),
            }
            if load_succeeded and ctx.measured_context and ctx.measured_context > 0:
                dense_profiles = _record_dense_sample(
                    dense_profiles, dense_identity, dense_sample
                )
                profile_saved = _save_dense_profiles(ctx.history_path, dense_profiles)
            else:
                profile_saved = False

            matching_dense_entry = next(
                (
                    item for item in dense_profiles
                    if _same_identity(item.get("identity", {}), dense_identity)
                ),
                None,
            )
            dense_samples = list(matching_dense_entry.get("samples", [])) if matching_dense_entry else []
            successful_load_count = _dense_profile_load_count(matching_dense_entry)
            next_load_number = successful_load_count + 1
            next_load_stage = (
                "second_load" if next_load_number == 2
                else "third_load" if next_load_number == 3
                else "runtime_refinement"
            )
            ctx.report["optimization_feedback"] = {
                "successful_runtime_loads": successful_load_count,
                "next_load_number": next_load_number,
                "next_load_stage": next_load_stage,
                "profile_sample_count": len(dense_samples),
                "profile_kind": "dense_context_growth",
            }
            growth_rate, growth_method, growth_contexts = _dense_context_growth_rate(
                dense_samples,
                dense_sample,
            )
            ctx.report["dense_profile"] = {
                "saved": bool(profile_saved),
                "sample_count": len(dense_samples),
                "sample_contexts": growth_contexts,
                "context_growth_method": growth_method,
                "context_growth_mib_per_token": (
                    round(growth_rate, 8) if growth_rate is not None else None
                ),
            }
            ctx.report["allocation"]["estimated_full_gpu_model_mib"] = (
                round(full_model_mib, 2) if full_model_mib is not None else None
            )
            ctx.report["allocation"]["estimated_full_gpu_requirement_mib"] = (
                round(full_required_mib, 2) if full_required_mib is not None else None
            )
            ctx.report["allocation"]["estimated_full_gpu_headroom_after_margin_mib"] = (
                round(full_headroom, 2) if full_headroom is not None else None
            )

            suggested_context: int | None = None
            context_details: dict[str, Any] | None = None
            if full_headroom is not None and growth_rate is not None:
                minimum_context = min(ctx.current_n_ctx, _DENSE_MIN_CONTEXT_TOKENS)
                suggested_context, context_details = _estimate_dense_context(
                    current_context=ctx.current_n_ctx,
                    current_headroom_mib=full_headroom,
                    context_growth_mib_per_token=growth_rate,
                    training_context_limit=ctx.training_context_limit,
                    minimum_context=minimum_context,
                )

            target_context = suggested_context or ctx.current_n_ctx
            projected_headroom = full_headroom
            if context_details is not None:
                projected_headroom = float(
                    context_details["projected_headroom_after_vram_safety_margin_mib"]
                )
            target_headroom = _DENSE_TARGET_HEADROOM_AFTER_MARGIN_MIB
            full_model_fits_target = (
                full_headroom is not None and full_headroom >= target_headroom
            )
            context_adjustment_fits = (
                suggested_context is not None
                and projected_headroom is not None
                and projected_headroom >= target_headroom
            )

            # A successful, fully resident model may use spare VRAM to raise
            # context. If it is short of the post-margin target, reduce context
            # first and preserve all model layers on the GPU whenever possible.
            keep_all_layers = full_model_mib is not None and (
                full_model_fits_target or context_adjustment_fits
            )
            if keep_all_layers:
                overrides: dict[str, Any] = {"n_gpu_layers": -1}
                status = "fits"
                if suggested_context is not None:
                    direction = context_details["direction"] if context_details else None
                    if suggested_context < ctx.current_n_ctx:
                        overrides["n_ctx"] = suggested_context
                        status = "reduce_context"
                    elif load_succeeded and all_layers_on_gpu:
                        overrides["n_ctx"] = suggested_context
                        status = "max_context_estimate"
                    else:
                        suggested_context = None
                        context_details = None

                ctx.report["recommended_settings"] = _recommended_settings_payload(
                    ctx.recommendation_settings, total_vram_mib=ctx.total_vram, overrides=overrides
                )
                ctx.report["recommendation_available"] = True
                ctx.report["recommendation_status"] = status
                ctx.report["recommendation_method"] = (
                    context_details["method"] if context_details else "measured_full_model_fit"
                )
                ctx.report["recommendation_details"] = context_details
                print("All model weights fit. Keep N_GPU_LAYERS = -1." if full_model_fits_target or status == "reduce_context" else "Full model placement fits at the recommended context.")
                if status == "reduce_context":
                    ctx.report["recommendation_reason"] = (
                        "The complete dense model fits on the GPU after reducing context. "
                        "The estimate stays at or below GGUF n_ctx_train and uses measured KV plus "
                        "context-dependent GPU-buffer growth, with a 10% growth cushion, "
                        "the configured safety margin, and an additional 512 MiB headroom target."
                    )
                    print("Full model placement fits after reducing runtime context; keep all layers on GPU.")
                    print(
                        f"Suggested N_CTX = {suggested_context:,} "
                        f"(current {ctx.current_n_ctx:,}; target headroom after margin "
                        f"{target_headroom:,.0f} MiB)."
                    )
                elif status == "max_context_estimate":
                    ctx.report["recommendation_reason"] = (
                        "All physical model layers fit. The context estimate uses measured "
                        "KV and other GPU-buffer growth and remains within the GGUF "
                        f"n_ctx_train maximum of {ctx.training_context_limit:,} tokens."
                    )
                    print("[MAXIMUM SAFE CONTEXT SUGGESTION]")
                    print("All physical model layers fit; context can be increased safely.")
                    print(
                        f"Suggested N_CTX = {suggested_context:,} "
                        f"(current {ctx.current_n_ctx:,}; GGUF maximum n_ctx_train "
                        f"{ctx.training_context_limit:,})."
                    )
                else:
                    ctx.report["recommendation_reason"] = (
                        "The estimated complete dense model fits with the configured safety "
                        "margin and the additional 512 MiB headroom target."
                    )
                    print(f"  N_CTX = {ctx.current_n_ctx:,}  # unchanged")
                print("  N_GPU_LAYERS = -1")
                if suggested_context is not None and "n_ctx" in overrides:
                    print(f"  N_CTX = {suggested_context:,}")
                print(
                    f"Estimated full-model headroom after the configured safety margin: "
                    f"{full_headroom:,.2f} MiB."
                )
                if context_details:
                    print(
                        f"Context growth model: {growth_method}; "
                        f"{growth_rate:,.8f} MiB/token before the 10% cushion."
                    )
            else:
                # The requested N_CTX was validated against n_ctx_train before analysis.
                # If the reduced context is still insufficient, reduce GPU layers.
                adjusted_context = (
                    suggested_context
                    if context_details and context_details["direction"] == "decrease"
                    else ctx.current_n_ctx
                )
                context_reclaim_mib = (
                    max(0, ctx.current_n_ctx - adjusted_context) * growth_rate * _CONTEXT_GROWTH_SAFETY_FACTOR
                    if growth_rate is not None else 0.0
                )
                current_non_model_mib = ctx.target_kv_mib + ctx.other_gpu_mib + ctx.measured_moe_cache_mib
                estimated_non_model_at_target = max(
                    0.0, current_non_model_mib - context_reclaim_mib
                )
                budget = (
                    min(ctx.total_vram, ctx.free_vram)
                    if ctx.free_vram is not None and ctx.free_vram > 0
                    else ctx.total_vram
                )
                allowed_model_mib = max(
                    0.0,
                    budget
                    - VRAM_SAFETY_MARGIN_MIB
                    - target_headroom
                    - estimated_non_model_at_target,
                )

                if layer_cost is not None and ctx.physical_layers:
                    layers = min(
                        ctx.physical_layers,
                        max(0, int(allowed_model_mib / layer_cost)),
                    )
                    while layers > 0 and layers * layer_cost > allowed_model_mib:
                        layers -= 1
                    overrides = {
                        "n_gpu_layers": layers,
                        "n_ctx": adjusted_context,
                    }
                    ctx.report["recommended_settings"] = _recommended_settings_payload(
                        ctx.recommendation_settings, total_vram_mib=ctx.total_vram, overrides=overrides
                    )
                    ctx.report["recommendation_available"] = True
                    ctx.report["recommendation_status"] = (
                        "reduce_context_and_gpu_layers"
                        if adjusted_context != ctx.current_n_ctx
                        else "reduce_gpu_layers"
                    )
                    ctx.report["recommendation_method"] = "measured_full_model_and_layer_cost"
                    ctx.report["recommendation_details"] = {
                        "estimated_full_model_mib": round(full_model_mib, 2)
                        if full_model_mib is not None else None,
                        "estimated_layer_cost_mib": round(layer_cost, 2),
                        "budget_mib": round(budget, 2),
                        "target_headroom_after_vram_safety_margin_mib": target_headroom,
                        "estimated_non_model_gpu_mib_at_target_context": round(
                            estimated_non_model_at_target, 2
                        ),
                        "allowed_gpu_model_mib": round(allowed_model_mib, 2),
                        "suggested_context": int(adjusted_context),
                        "context_growth_method": growth_method,
                        "context_growth_mib_per_token": (
                            round(growth_rate, 8) if growth_rate is not None else None
                        ),
                        "profile_contexts": growth_contexts,
                        "profile_saved": bool(profile_saved),
                    }
                    ctx.report["recommendation_reason"] = (
                        "Reducing context within the GGUF n_ctx_train maximum is not sufficient "
                        "to preserve the full dense model on the GPU. Reduce GPU layers as well; the "
                        "estimate uses measured model-buffer size per physical layer and "
                        "retains both the configured safety margin and 512 MiB additional headroom."
                    )
                    print("All GPU layers do not fit the available VRAM; reduce ordinary GPU-layer placement.")
                    print("The full model does not fit within the VRAM budget at the target context.")
                    print(
                        f"  N_CTX = {adjusted_context:,}"
                        + ("  # reduced to preserve GPU placement" if adjusted_context != ctx.current_n_ctx else "  # unchanged")
                    )
                    print(f"  N_GPU_LAYERS = {layers}")
                    print(f"Estimated model cost per physical layer: {layer_cost:,.2f} MiB")
                    print(f"Estimated model-buffer budget: {allowed_model_mib:,.2f} MiB")
                    print(
                        f"Target headroom after the {VRAM_SAFETY_MARGIN_MIB:,.0f} MiB "
                        f"safety margin: {target_headroom:,.0f} MiB."
                    )
                else:
                    ctx.report["recommendation_status"] = "insufficient_dense_layer_data"
                    ctx.report["recommendation_reason"] = (
                        "The complete dense model does not fit, and layer-allocation counts "
                        "are unavailable for a safe GPU-layer estimate."
                    )
                    print(
                        "Cannot calculate a safe N_GPU_LAYERS value: physical layer "
                        "allocation counts are missing."
                    )

            print(f"Dense allocation profile saved: {'YES' if profile_saved else 'NO / not recorded'}")
        else:
            print("\n[RECOMMENDATION]")
            print("Unavailable: model architecture could not be classified as dense or MoE.")
        print("=" * 76)
        return ctx.report
