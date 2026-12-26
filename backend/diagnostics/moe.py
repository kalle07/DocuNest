"""Measured and conservative Mixture-of-Experts placement calculations."""

from __future__ import annotations

import math
from typing import Any

from ..config import VRAM_SAFETY_MARGIN_MIB
from .profiles import (
    _gpu_requirement,
    _hydrate_profile_cpu_mapped_values,
    _load_profiles,
    _profile_fits,
    _profile_headroom,
    _profile_load_count,
    _record_profile,
    _same_identity,
    _save_profiles,
)
from .settings import _format_gpu_layers, _recommended_settings_payload

_MOE_ESTIMATE_LAYER_COST_FACTOR = 0.75
_MOE_ESTIMATE_EXTRA_LAYER_BUFFER = 1
_MOE_ESTIMATE_NO_MEASUREMENT_RATIO = 0.85
_MOE_OPTIMIZE_TARGET_HEADROOM_AFTER_MARGIN_MIB = 0.0


def _estimate_observed_moe_layer_saving(
    profiles: list[dict[str, Any]],
    current_sample: dict[str, Any],
) -> tuple[float | None, str]:
    """Estimate GPU memory saved by the next CPU-MoE offload unit.

    When at least two compatible measurements exist, use the local empirical
    curve segment at the current N_CPU_MOE value. A single explicit host-expert
    measurement remains a fallback; CPU-mapped bytes alone are not treated as
    expert-only memory for the overflow direction.
    """
    segments, source = _build_piecewise_moe_gpu_cost_curve(profiles, current_sample)
    current_count = int(current_sample.get("n_cpu_moe", 0))
    segment = _piecewise_cost_for_added_offload_layer(segments, current_count)
    if segment is not None:
        return float(segment["gpu_saving_per_layer_mib"]), source

    host_experts = current_sample.get("host_experts_mib")
    if current_count > 0 and host_experts is not None and float(host_experts) > 0:
        return (
            float(host_experts) / current_count,
            "single-load explicit host-expert allocation / current N_CPU_MOE",
        )

    return None, "no corroborated piecewise curve or explicit host-expert measurement"


def _compatible_moe_profiles(
    profiles: list[dict[str, Any]],
    current_sample: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return samples that differ only by their N_CPU_MOE setting."""
    current_context = current_sample.get("context")
    comparable = [
        item for item in profiles
        if item.get("load_succeeded", True) is not False
        and item.get("n_gpu_layers") == current_sample.get("n_gpu_layers")
        and (
            current_context is None
            or item.get("context", item.get("identity", {}).get("n_ctx")) in (None, current_context)
        )
        and bool(item.get("cpu_moe")) == bool(current_sample.get("cpu_moe"))
        and int(item.get("moe_cache_size", 0)) == int(current_sample.get("moe_cache_size", 0))
        and abs(
            float(item.get("moe_cache_cpu_share", 0.0))
            - float(current_sample.get("moe_cache_cpu_share", 0.0))
        ) < 1e-9
    ]
    # A single sample is retained per setting by _record_profile. Sort by the
    # actual setting so file/load order cannot affect curve construction.
    comparable.sort(key=lambda item: int(item.get("n_cpu_moe", 0)))
    return comparable


def _build_piecewise_moe_gpu_cost_curve(
    profiles: list[dict[str, Any]],
    current_sample: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    """Build local measured costs for returning offloaded MoE weights to GPU.

    Each segment is based on two adjacent, actually loaded N_CPU_MOE settings.
    It does not assume a globally constant per-layer cost. CPU-mapped/host
    movement must corroborate the GPU-buffer change and the combined model
    buffer total must remain stable before a segment is accepted.
    """
    comparable = _compatible_moe_profiles(profiles, current_sample)
    segments: list[dict[str, Any]] = []

    for lower, higher in zip(comparable, comparable[1:]):
        lower_count = int(lower.get("n_cpu_moe", 0))
        higher_count = int(higher.get("n_cpu_moe", 0))
        delta_count = higher_count - lower_count
        if delta_count <= 0:
            continue

        # More CPU-MoE offload should reduce GPU model buffers.
        gpu_increase_when_returning = (
            float(lower.get("gpu_model_mib", 0.0))
            - float(higher.get("gpu_model_mib", 0.0))
        ) / delta_count
        if gpu_increase_when_returning <= 0:
            continue

        corroborating_costs: list[float] = []
        corroborating_savings: list[float] = []
        lower_host = lower.get("host_experts_mib")
        higher_host = higher.get("host_experts_mib")
        if lower_host is not None and higher_host is not None:
            host_growth = (float(higher_host) - float(lower_host)) / delta_count
            if host_growth > 0:
                corroborating_costs.append(host_growth)
                corroborating_savings.append(host_growth)

        lower_cpu = lower.get("cpu_mapped_mib")
        higher_cpu = higher.get("cpu_mapped_mib")
        stable_total = False
        cpu_growth: float | None = None
        if lower_cpu is not None and higher_cpu is not None:
            lower_total = float(lower.get("gpu_model_mib", 0.0)) + float(lower_cpu)
            higher_total = float(higher.get("gpu_model_mib", 0.0)) + float(higher_cpu)
            tolerance = max(256.0, max(lower_total, higher_total) * 0.02)
            cpu_growth = (float(higher_cpu) - float(lower_cpu)) / delta_count
            stable_total = abs(higher_total - lower_total) <= tolerance
            if stable_total and cpu_growth > 0:
                corroborating_costs.append(cpu_growth)
                corroborating_savings.append(cpu_growth)

        # A segment is only trusted when CPU/host residency confirms that the
        # GPU change represents moved model weights, not unrelated allocations.
        if not corroborating_costs:
            continue

        segment_cost = max(gpu_increase_when_returning, *corroborating_costs)
        segment_saving = min(gpu_increase_when_returning, *corroborating_savings)
        segments.append({
            "lower_n_cpu_moe": lower_count,
            "upper_n_cpu_moe": higher_count,
            "gpu_cost_per_layer_mib": segment_cost,
            "gpu_delta_per_layer_mib": gpu_increase_when_returning,
            "gpu_saving_per_layer_mib": segment_saving,
            "cpu_mapped_delta_per_layer_mib": cpu_growth if stable_total else None,
            "source": "measured adjacent profile segment",
        })

    if segments:
        return segments, "piecewise measured GPU/CPU allocation profile"

    # One first-load sample cannot define a curve. Keep a conservative upper-
    # bound proxy for the second-load estimate, without modifying the separate
    # pre-load GGUF 75% heuristic.
    current_count = int(current_sample.get("n_cpu_moe", 0))
    if current_count > 0:
        cpu_mapped = current_sample.get("cpu_mapped_mib")
        host_experts = current_sample.get("host_experts_mib")
        if cpu_mapped is not None and float(cpu_mapped) > 0:
            return [], (
                f"single-load CPU-mapped upper-bound proxy "
                f"({float(cpu_mapped):,.2f} MiB / {current_count} offload units)"
            )
        if host_experts is not None and float(host_experts) > 0:
            return [], (
                f"single-load host-expert proxy "
                f"({float(host_experts):,.2f} MiB / {current_count} offload units)"
            )
    return [], "no measured allocation curve or usable single-load proxy"


def _piecewise_cost_for_returned_layer(
    segments: list[dict[str, Any]],
    old_n_cpu_moe: int,
) -> dict[str, Any] | None:
    """Get the local segment cost for changing N_CPU_MOE by one toward GPU.

    The layer interval [old-1, old] is matched to its measured segment. Outside
    the measured range, the nearest end segment is used for conservative local
    extrapolation. This preserves non-linear differences between segments.
    """
    if not segments:
        return None
    new_value = old_n_cpu_moe - 1
    midpoint = (old_n_cpu_moe + new_value) / 2.0

    containing = [
        segment for segment in segments
        if float(segment["lower_n_cpu_moe"]) <= midpoint <= float(segment["upper_n_cpu_moe"])
    ]
    if containing:
        return min(
            containing,
            key=lambda segment: float(segment["gpu_cost_per_layer_mib"]),
        )

    def interval_distance(segment: dict[str, Any]) -> float:
        low = float(segment["lower_n_cpu_moe"])
        high = float(segment["upper_n_cpu_moe"])
        if midpoint < low:
            return low - midpoint
        if midpoint > high:
            return midpoint - high
        return 0.0

    return min(segments, key=interval_distance)


def _piecewise_cost_for_added_offload_layer(
    segments: list[dict[str, Any]],
    old_n_cpu_moe: int,
) -> dict[str, Any] | None:
    """Get the local measured saving when N_CPU_MOE increases by one."""
    if not segments:
        return None
    midpoint = old_n_cpu_moe + 0.5
    containing = [
        segment for segment in segments
        if float(segment["lower_n_cpu_moe"]) <= midpoint <= float(segment["upper_n_cpu_moe"])
    ]
    if containing:
        return min(
            containing,
            key=lambda segment: float(segment["gpu_saving_per_layer_mib"]),
        )

    def interval_distance(segment: dict[str, Any]) -> float:
        low = float(segment["lower_n_cpu_moe"])
        high = float(segment["upper_n_cpu_moe"])
        if midpoint < low:
            return low - midpoint
        if midpoint > high:
            return midpoint - high
        return 0.0

    return min(segments, key=interval_distance)


def _moe_headroom_optimization_recommendation(
    *,
    settings: dict[str, Any],
    current_sample: dict[str, Any],
    profiles: list[dict[str, Any]],
    total_vram_mib: float,
    physical_headroom_mib: float,
    live_headroom_mib: float | None,
    architecture: str | None,
    block_count: int | None,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Suggest a second-load N_CPU_MOE from a measured piecewise allocation curve.

    ``headroom`` is already reduced by ``VRAM_SAFETY_MARGIN_MIB``. The
    optimizer returns complete offload units to the GPU only while the
    piecewise measured allocation curve predicts that at least the configured
    safety reserve remains. With one sample, CPU-mapped/host-expert bytes are
    used as a conservative upper-bound proxy. The suggestion is never loaded
    automatically; the user must apply it and press Reload.
    """
    current_n_cpu = int(current_sample.get("n_cpu_moe", 0))
    current_n_gpu = int(current_sample.get("n_gpu_layers", -1))
    current_cpu_moe = bool(current_sample.get("cpu_moe", False))
    headroom = live_headroom_mib if live_headroom_mib is not None else physical_headroom_mib

    total_moe_layers = (
        int(block_count)
        if (architecture or "").lower() == "qwen35moe" and block_count and block_count > 0
        else None
    )
    details: dict[str, Any] = {
        "method": "piecewise_measured_moe_curve",
        "current_n_cpu_moe": current_n_cpu,
        "current_headroom_after_margin_mib": round(headroom, 2),
        "safety_margin_mib": float(VRAM_SAFETY_MARGIN_MIB),
        "target_headroom_after_margin_mib": _MOE_OPTIMIZE_TARGET_HEADROOM_AFTER_MARGIN_MIB,
        "total_moe_layers": total_moe_layers,
    }

    if current_cpu_moe or current_n_gpu != -1 or current_n_cpu <= 0:
        return None, "Current settings do not allow partial-MoE optimization with all ordinary GPU layers retained.", details
    if headroom <= _MOE_OPTIMIZE_TARGET_HEADROOM_AFTER_MARGIN_MIB:
        return None, (
            f"Current free VRAM is already at or below the configured "
            f"{VRAM_SAFETY_MARGIN_MIB:.0f} MiB safety reserve."
        ), details

    segments, curve_source = _build_piecewise_moe_gpu_cost_curve(profiles, current_sample)
    details["measured_curve_segments"] = segments
    details["cost_source"] = curve_source

    # Determine the maximum whole number of offload units that can be returned
    # to the GPU while keeping at least VRAM_SAFETY_MARGIN_MIB genuinely free.
    # For a measured curve, each step uses the local segment cost, allowing
    # different marginal costs in different N_CPU_MOE ranges.
    available_after_margin = max(0.0, headroom)
    maximum_steps = current_n_cpu
    if total_moe_layers is not None:
        maximum_steps = min(maximum_steps, total_moe_layers)

    returned_layers = 0
    estimated_gpu_increase = 0.0
    used_segment_costs: list[float] = []
    single_sample_cost: float | None = None

    if not segments:
        if current_n_cpu > 0:
            cpu_mapped = current_sample.get("cpu_mapped_mib")
            host_experts = current_sample.get("host_experts_mib")
            if cpu_mapped is not None and float(cpu_mapped) > 0:
                single_sample_cost = float(cpu_mapped) / current_n_cpu
            elif host_experts is not None and float(host_experts) > 0:
                single_sample_cost = float(host_experts) / current_n_cpu
        if single_sample_cost is None or single_sample_cost <= 0:
            return None, "There is no paired allocation curve or usable single-load proxy to safely reduce N_CPU_MOE.", details

        # An aggregate CPU-mapped buffer includes non-expert weights. Dividing
        # it by the configured offload count is therefore an upper-bound proxy,
        # not a claim that every MoE layer has this size.
        while returned_layers < maximum_steps:
            next_total = estimated_gpu_increase + single_sample_cost
            if next_total > available_after_margin:
                break
            estimated_gpu_increase = next_total
            returned_layers += 1
            used_segment_costs.append(single_sample_cost)
        details["single_sample_upper_bound_cost_mib"] = round(single_sample_cost, 2)
    else:
        for old_count in range(current_n_cpu, current_n_cpu - maximum_steps, -1):
            segment = _piecewise_cost_for_returned_layer(segments, old_count)
            if segment is None:
                break
            step_cost = float(segment["gpu_cost_per_layer_mib"])
            next_total = estimated_gpu_increase + step_cost
            if next_total > available_after_margin:
                break
            estimated_gpu_increase = next_total
            returned_layers += 1
            used_segment_costs.append(step_cost)

    target_n_cpu = max(0, current_n_cpu - returned_layers)
    if total_moe_layers is not None:
        target_n_cpu = min(target_n_cpu, total_moe_layers)
    returned_layers = current_n_cpu - target_n_cpu

    details.update({
        "layers_returned_to_gpu": returned_layers,
        "suggested_n_cpu_moe": target_n_cpu,
        "gpu_cost_per_reduced_offload_layer_mib": (
            round(used_segment_costs[0], 2) if used_segment_costs else None
        ),
        "estimated_gpu_increase_mib": round(estimated_gpu_increase, 2),
        "estimated_headroom_after_margin_mib": round(
            headroom - estimated_gpu_increase, 2
        ),
        "estimated_actual_free_vram_mib": round(
            headroom - estimated_gpu_increase + VRAM_SAFETY_MARGIN_MIB, 2
        ),
        "step_costs_mib": [round(value, 2) for value in used_segment_costs],
    })

    if returned_layers <= 0:
        return None, (
            f"No complete MoE offload unit can be returned to GPU while retaining "
            f"the {VRAM_SAFETY_MARGIN_MIB:.0f} MiB safety reserve. Keep the current setting."
        ), details

    payload = _recommended_settings_payload(
        settings,
        total_vram_mib=total_vram_mib,
        overrides={
            "n_gpu_layers": -1,
            "cpu_moe": False,
            "n_cpu_moe": target_n_cpu,
        },
    )
    estimated_after_margin = headroom - estimated_gpu_increase
    reason = (
        f"The current load has {headroom + VRAM_SAFETY_MARGIN_MIB:,.0f} MiB actually free. "
        f"Using {curve_source}, return {returned_layers} MoE offload unit(s) to GPU: "
        f"N_CPU_MOE {current_n_cpu} → {target_n_cpu}. "
        f"Estimated GPU increase: {estimated_gpu_increase:,.0f} MiB. "
        f"Estimated remaining free VRAM: "
        f"{estimated_after_margin + VRAM_SAFETY_MARGIN_MIB:,.0f} MiB, "
        f"retaining the {VRAM_SAFETY_MARGIN_MIB:.0f} MiB safety reserve."
    )
    return payload, reason, details


def _conservative_moe_recommendation(
    *,
    settings: dict[str, Any],
    current_sample: dict[str, Any],
    profiles: list[dict[str, Any]],
    total_vram_mib: float,
    free_vram_mib: float | None,
    required_gpu_mib: float,
    safety_margin_mib: float,
    architecture: str | None,
    block_count: int | None,
    repeating_layers_loaded: int | None,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Return a conservative rough MoE setting when no measured profile fits.

    Qwen35MoE is the one architecture for which this application treats GGUF
    ``block_count`` as the MoE-layer count, based on the user's verified models.
    Other MoE architectures keep their layer total unknown.
    """
    current_n_cpu = int(current_sample.get("n_cpu_moe", 0))
    current_n_gpu = int(current_sample.get("n_gpu_layers", -1))
    force_all_cpu = bool(current_sample.get("cpu_moe", False))

    is_qwen35moe = (architecture or "").lower() == "qwen35moe"
    total_moe_layers = block_count if is_qwen35moe and block_count and block_count > 0 else None

    # If a live free-VRAM reading is available, use the tighter of that and
    # physical VRAM. A zero reading usually means the log was captured after
    # an existing allocation, so use physical VRAM for the clean restart.
    budget_mib = float(total_vram_mib)
    if free_vram_mib is not None and free_vram_mib > 0:
        budget_mib = min(budget_mib, float(free_vram_mib))

    deficit_mib = max(
        0.0,
        float(required_gpu_mib) + float(safety_margin_mib) - budget_mib,
    )
    if deficit_mib <= 0:
        payload = _recommended_settings_payload(
            settings, total_vram_mib=total_vram_mib
        )
        return payload, "The current measured MoE allocation fits with the configured VRAM safety margin.", {
            "method": "current_measured_fit",
            "budget_mib": round(budget_mib, 2),
            "deficit_mib": 0.0,
        }

    debug: dict[str, Any] = {
        "method": "conservative_moe_estimate",
        "budget_mib": round(budget_mib, 2),
        "deficit_mib": round(deficit_mib, 2),
        "total_moe_layers": total_moe_layers,
    }

    target_n_cpu = current_n_cpu
    remaining_deficit = deficit_mib
    reason_parts: list[str] = []

    if not force_all_cpu:
        segments, curve_source = _build_piecewise_moe_gpu_cost_curve(profiles, current_sample)
        if segments:
            # Add CPU offload one unit at a time. Each step uses the local
            # measured segment, so a non-linear curve is preserved instead of
            # applying one global average to all future layers.
            maximum_n_cpu = total_moe_layers if total_moe_layers is not None else 4096
            target_n_cpu = current_n_cpu
            conservative_savings: list[float] = []
            segment_sources: list[str] = []

            while remaining_deficit > 0 and target_n_cpu < maximum_n_cpu:
                segment = _piecewise_cost_for_added_offload_layer(segments, target_n_cpu)
                if segment is None:
                    break
                observed_step_saving = float(segment["gpu_saving_per_layer_mib"])
                safe_step_saving = observed_step_saving * _MOE_ESTIMATE_LAYER_COST_FACTOR
                if safe_step_saving <= 0:
                    break
                target_n_cpu += 1
                conservative_savings.append(safe_step_saving)
                segment_sources.append(
                    f"{segment['lower_n_cpu_moe']}–{segment['upper_n_cpu_moe']}"
                )
                remaining_deficit = max(0.0, remaining_deficit - safe_step_saving)

            # Preserve the existing one-layer overflow buffer, but calculate
            # that layer from its own local segment as well.
            safety_layer_added = False
            if remaining_deficit <= 0 and target_n_cpu < maximum_n_cpu:
                segment = _piecewise_cost_for_added_offload_layer(segments, target_n_cpu)
                if segment is not None:
                    safety_layer_saving = (
                        float(segment["gpu_saving_per_layer_mib"])
                        * _MOE_ESTIMATE_LAYER_COST_FACTOR
                    )
                    if safety_layer_saving > 0:
                        target_n_cpu += 1
                        conservative_savings.append(safety_layer_saving)
                        segment_sources.append(
                            f"{segment['lower_n_cpu_moe']}–{segment['upper_n_cpu_moe']}"
                        )
                        remaining_deficit = max(0.0, remaining_deficit - safety_layer_saving)
                        safety_layer_added = True

            moved_layers = max(0, target_n_cpu - current_n_cpu)
            debug.update({
                "saving_source": curve_source,
                "piecewise_curve_ranges_used": segment_sources,
                "conservative_step_savings_mib": [
                    round(value, 2) for value in conservative_savings
                ],
                "conservative_moe_layer_saving_mib": (
                    round(min(conservative_savings), 2) if conservative_savings else 0.0
                ),
            })
            reason_parts.append(
                "Used local piecewise measured GPU/CPU allocation segments with a 25% conservative discount"
            )
            reason_parts.append(
                f"added {moved_layers} CPU-MoE layer(s)"
                + (" including one additional safety layer" if safety_layer_added else "")
            )
        else:
            observed_saving, saving_source = _estimate_observed_moe_layer_saving(
                profiles, current_sample
            )
            if observed_saving is not None and observed_saving > 0:
                safe_saving = observed_saving * _MOE_ESTIMATE_LAYER_COST_FACTOR
                debug.update({
                    "observed_moe_layer_saving_mib": round(observed_saving, 2),
                    "conservative_moe_layer_saving_mib": round(safe_saving, 2),
                    "saving_source": saving_source,
                })
                additional_layers = math.ceil(deficit_mib / safe_saving)
                additional_layers += _MOE_ESTIMATE_EXTRA_LAYER_BUFFER
                if total_moe_layers is not None:
                    target_n_cpu = max(
                        current_n_cpu,
                        min(total_moe_layers, current_n_cpu + additional_layers),
                    )
                else:
                    # Do not use another architecture's block_count as an MoE-layer
                    # total. Keep the estimate bounded by the public API field size.
                    target_n_cpu = min(4096, current_n_cpu + additional_layers)
                moved_layers = max(0, target_n_cpu - current_n_cpu)
                remaining_deficit = max(0.0, deficit_mib - moved_layers * safe_saving)
                reason_parts.append(
                    f"Estimated {safe_saving:,.0f} MiB VRAM saved per additional CPU-MoE layer "
                    f"({saving_source}; 25% conservative discount)"
                )
                reason_parts.append(
                    f"added {moved_layers} layer(s), including a {_MOE_ESTIMATE_EXTRA_LAYER_BUFFER}-layer safety reserve"
                )
            else:
                # Keep the pre-load heuristic separate. When exact allocations
                # are unavailable after load, use a documented conservative
                # fallback rather than changing that initial estimate.
                if total_moe_layers is not None:
                    heuristic_base = math.ceil(
                        total_moe_layers * _MOE_ESTIMATE_NO_MEASUREMENT_RATIO
                    )
                    target_n_cpu = max(
                        current_n_cpu,
                        min(
                            total_moe_layers,
                            max(current_n_cpu + 1, heuristic_base + 1),
                        ),
                    )
                    moved_layers = max(0, target_n_cpu - current_n_cpu)
                    reason_parts.append(
                        "No usable allocation curve or host-expert bytes; used an 85% post-load fallback plus one safety layer"
                    )
                else:
                    target_n_cpu = max(current_n_cpu + 1, 20)
                    moved_layers = target_n_cpu - current_n_cpu
                    reason_parts.append(
                        "No usable allocation curve, host-expert bytes, or verified MoE-layer total; used the minimum-20 fallback plus one safety layer"
                    )

    overrides: dict[str, Any] = {
        "cpu_moe": force_all_cpu,
        "n_cpu_moe": target_n_cpu,
        "n_gpu_layers": current_n_gpu,
    }

    # Only after the estimated partial-MoE offload reaches every known Qwen35MoE
    # block do we reduce ordinary GPU layer placement. CPU_MOE=True already
    # forces all expert layers to the host, so it skips directly to this stage.
    moe_fully_offloaded = force_all_cpu or (
        total_moe_layers is not None and target_n_cpu >= total_moe_layers
    )
    if remaining_deficit > 0 and moe_fully_offloaded:
        ordinary_layers = repeating_layers_loaded or total_moe_layers or block_count
        if ordinary_layers and ordinary_layers > 0 and current_n_gpu != 0:
            average_gpu_layer = float(current_sample["gpu_model_mib"]) / ordinary_layers
            safe_gpu_layer = average_gpu_layer * _MOE_ESTIMATE_LAYER_COST_FACTOR
            if safe_gpu_layer > 0:
                layers_to_remove = math.ceil(remaining_deficit / safe_gpu_layer)
                layers_to_remove += _MOE_ESTIMATE_EXTRA_LAYER_BUFFER
                currently_gpu_layers = (
                    current_n_gpu if current_n_gpu >= 0 else ordinary_layers
                )
                target_n_gpu = max(0, currently_gpu_layers - layers_to_remove)
                actual_removed = max(0, currently_gpu_layers - target_n_gpu)
                remaining_deficit = max(
                    0.0, remaining_deficit - actual_removed * safe_gpu_layer
                )
                overrides["n_gpu_layers"] = target_n_gpu
                reason_parts.append(
                    f"all MoE layers are offloaded; then reduced N_GPU_LAYERS by {actual_removed} "
                    f"using a conservative {safe_gpu_layer:,.0f} MiB per ordinary layer estimate"
                )

    overrides["n_cpu_moe"] = target_n_cpu
    payload = _recommended_settings_payload(
        settings, total_vram_mib=total_vram_mib, overrides=overrides
    )
    if total_moe_layers is not None:
        layer_text = f"of {total_moe_layers} known Qwen35MoE layers"
    else:
        layer_text = "(total MoE-layer count not verified)"
    reason = (
        f"Conservative rough estimate from this llama.cpp load: N_CPU_MOE "
        f"{current_n_cpu} → {target_n_cpu} {layer_text}. "
        + "; ".join(reason_parts)
        + (
            f". Estimated remaining VRAM deficit after this suggestion: {remaining_deficit:,.0f} MiB."
            if remaining_deficit > 0 else
            ". Estimate includes the configured VRAM safety margin."
        )
    )
    debug.update({
        "suggested_n_cpu_moe": target_n_cpu,
        "suggested_n_gpu_layers": overrides["n_gpu_layers"],
        "estimated_remaining_deficit_mib": round(remaining_deficit, 2),
    })
    return payload, reason, debug


def _recommend_moe_model(ctx: Any) -> dict[str, Any]:
    """Apply one model-family recommendation branch to shared load state."""
    profiles = _load_profiles(ctx.history_path)
    matching_profiles = [
        item for item in profiles if _same_identity(item.get("identity", {}), ctx.identity)
    ]
    matching_profiles = _hydrate_profile_cpu_mapped_values(
        matching_profiles, ctx.current_sample
    )
    updated_profiles = _record_profile(matching_profiles, ctx.identity, ctx.current_sample)
    saved = _save_profiles(ctx.history_path, updated_profiles)
    successful_load_count = _profile_load_count(updated_profiles)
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
        "profile_setting_count": len(updated_profiles),
        "profile_kind": "moe_piecewise_allocation",
    }
    print("\n[MoE ALLOCATION PROFILE]")
    print("N_CPU_MOE is treated as a discrete backend setting, NOT as a count of equal-sized blocks.")
    print("Host-expert bytes are never divided by GGUF block_count.")
    print("When dedicated host-expert cache bytes are absent, paired CPU-mapped buffer deltas are used only if the combined model-buffer total is stable.")
    print(f"Stored placement settings for this model/GPU profile: {len(updated_profiles)}")
    print(
        "Samples comparable to the current context and placement: "
        f"{len(_compatible_moe_profiles(updated_profiles, ctx.current_sample))}"
    )
    for item in sorted(updated_profiles, key=lambda row: (row["n_gpu_layers"], row["n_cpu_moe"])):
        physical_headroom, live_headroom = _profile_headroom(item)
        live_text = f"{live_headroom:,.2f} MiB" if live_headroom is not None else "not measured"
        print(
            f"  N_CPU_MOE={item['n_cpu_moe']}, N_GPU_LAYERS={item['n_gpu_layers']}: "
            f"GPU model={item['gpu_model_mib']:,.2f} MiB, "
            f"CPU-mapped model={float(item.get('cpu_mapped_mib', 0.0)):,.2f} MiB, "
            f"physical headroom={physical_headroom:,.2f} MiB, "
            f"observed free headroom={live_text}"
        )
    print(f"Allocation profile saved: {'YES' if saved else 'NO (could not write profile file)'}")
    current_sample_fits = _profile_fits(ctx.current_sample)
    current_context = ctx.current_sample.get("context")
    full_gpu_candidates = [
        item for item in updated_profiles
        if item.get("n_gpu_layers") == -1
        and item.get("load_succeeded", True) is not False
        and (
            current_context is None
            or item.get("context", item.get("identity", {}).get("n_ctx")) in (None, current_context)
        )
        and _profile_fits(item)
    ]
    selected_measured_profile: dict[str, Any] | None = None
    second_load_suggestion: tuple[dict[str, Any], str, dict[str, Any]] | None = None
    if current_sample_fits and ctx.current_n_gpu_layers == -1:
        physical_headroom, live_headroom = _profile_headroom(ctx.current_sample)
        if physical_headroom is not None:
            suggested, reason, details = _moe_headroom_optimization_recommendation(
                settings=ctx.recommendation_settings,
                current_sample=ctx.current_sample,
                profiles=updated_profiles,
                total_vram_mib=float(ctx.total_vram),
                physical_headroom_mib=float(physical_headroom),
                live_headroom_mib=live_headroom,
                architecture=ctx.architecture,
                block_count=ctx.block_count,
            )
            if suggested is not None:
                second_load_suggestion = (suggested, reason, details)
        if second_load_suggestion is None:
            selected_measured_profile = ctx.current_sample
    elif full_gpu_candidates:
        known_safe = min(
            full_gpu_candidates,
            key=lambda item: int(item.get("n_cpu_moe", 0)),
        )
        # A directly tested adjacent setting is preferable to extrapolation.
        # Otherwise the conservative overflow branch estimates an intermediate
        # setting from the observed allocation slope.
        if int(known_safe.get("n_cpu_moe", 0)) <= ctx.current_n_cpu_moe + 1:
            selected_measured_profile = known_safe
    if second_load_suggestion is not None:
        suggested, reason, estimate_details = second_load_suggestion
        ctx.report["recommended_settings"] = suggested
        ctx.report["recommendation_available"] = True
        ctx.report["recommendation_status"] = "conservative_moe_optimization"
        ctx.report["recommendation_method"] = estimate_details.get("method")
        ctx.report["recommendation_details"] = estimate_details
        ctx.report["recommendation_reason"] = reason
        print("\n[SECOND-LOAD MOE OPTIMIZATION]")
        print("The measured load leaves VRAM available beyond the configured safety reserve.")
        print(
            f"The suggestion targets the {next_load_number} load pass using "
            f"{successful_load_count} successful runtime measurement(s)."
        )
        print("Nothing is reloaded automatically; Apply suggestion only prefills editable fields.")
        print(
            f"The optimizer preserves at least {VRAM_SAFETY_MARGIN_MIB:,.0f} MiB "
            "of observed free VRAM."
        )
        print(reason)
        print("Suggested next settings (apply manually, then press RELOAD MODEL):")
        print(f"  N_GPU_LAYERS = -1")
        print(ctx.format_recommended_context(suggested))
        print(f"  CPU_MOE = False  # partial offload controlled by N_CPU_MOE")
        print(f"  N_CPU_MOE = {int(suggested['n_cpu_moe'])}")
        print(f"  MOE_CACHE_SIZE = {suggested['moe_cache_size_gib']}")
        print(f"  MOE_CACHE_CPU_SHARE = {suggested['moe_cache_cpu_share']}")
    elif selected_measured_profile is not None:
        best = selected_measured_profile
        ctx.report["recommended_settings"] = _recommended_settings_payload(
            ctx.recommendation_settings,
            total_vram_mib=ctx.total_vram,
            overrides={
                "n_gpu_layers": int(best["n_gpu_layers"]),
                "cpu_moe": bool(best["cpu_moe"]),
                "n_cpu_moe": int(best["n_cpu_moe"]),
                "moe_cache_size_gib": int(best["moe_cache_size"]) / (1024**3),
                "moe_cache_cpu_share": float(best["moe_cache_cpu_share"]),
            },
        )
        ctx.report["recommendation_available"] = True
        ctx.report["recommendation_status"] = "measured_profile_fit"
        ctx.report["recommendation_reason"] = (
            "Selected a previously measured MoE configuration that fits with all ordinary layers on GPU."
        )
        print("\n[RECOMMENDED STARTING CONFIGURATION]")
        print("A measured MoE configuration fits with all ordinary layers on GPU.")
        print("Selected from real load measurements; no per-layer extrapolation was used.")
        selected_required = _gpu_requirement(best)
        selected_physical, selected_live = _profile_headroom(best)
        print(f"Selected measured GPU requirement: {selected_required:,.2f} MiB")
        print(f"Physical headroom after safety margin: {selected_physical:,.2f} MiB")
        if selected_live is not None:
            print(f"Headroom in the run where this setting was measured: {selected_live:,.2f} MiB")
        print("Recommended settings (apply manually before restarting):")
        print(f"  N_GPU_LAYERS = {_format_gpu_layers(int(best['n_gpu_layers']))}")
        print(ctx.format_recommended_context(ctx.report["recommended_settings"]))
        print(f"  CPU_MOE = {str(bool(best['cpu_moe']))}  # force all MoE layers to CPU")
        print(f"  N_CPU_MOE = {int(best['n_cpu_moe'])}  # partial offload count; independent of CPU_MOE")
        print(f"  MOE_CACHE_SIZE = {int(best['moe_cache_size'])}")
        print(f"  MOE_CACHE_CPU_SHARE = {float(best['moe_cache_cpu_share'])}")
        if int(best["n_cpu_moe"]) == ctx.current_n_cpu_moe and int(best["n_gpu_layers"]) == ctx.current_n_gpu_layers:
            print("This is the currently loaded setting; keep it unchanged.")
        print("Note: recommendations are based on tested settings for this exact model/GPU/KV/context profile.")
    else:
        print("\n[CONSERVATIVE MOE ESTIMATE]")
        suggested, reason, estimate_details = _conservative_moe_recommendation(
            settings=ctx.recommendation_settings,
            current_sample=ctx.current_sample,
            profiles=updated_profiles,
            total_vram_mib=float(ctx.total_vram),
            free_vram_mib=ctx.free_vram,
            required_gpu_mib=ctx.current_required_mib,
            safety_margin_mib=VRAM_SAFETY_MARGIN_MIB,
            architecture=ctx.architecture,
            block_count=ctx.block_count,
            repeating_layers_loaded=ctx.repeating_layers_loaded,
        )
        if suggested is not None:
            ctx.report["recommended_settings"] = suggested
            ctx.report["recommendation_available"] = True
            ctx.report["recommendation_status"] = "conservative_moe_estimate"
            ctx.report["recommendation_method"] = estimate_details.get("method")
            ctx.report["recommendation_details"] = estimate_details
            ctx.report["recommendation_reason"] = reason
            print(reason)
            print("Recommended settings (rough estimate; review before applying):")
            print(f"  N_GPU_LAYERS = {_format_gpu_layers(int(suggested['n_gpu_layers']))}")
            print(ctx.format_recommended_context(suggested))
            print(f"  CPU_MOE = {str(bool(suggested['cpu_moe']))}  # force all MoE layers to CPU")
            print(f"  N_CPU_MOE = {int(suggested['n_cpu_moe'])}  # conservative partial offload estimate")
            print(f"  MOE_CACHE_SIZE = {suggested['moe_cache_size_gib']}")
            print(f"  MOE_CACHE_CPU_SHARE = {suggested['moe_cache_cpu_share']}")
            ctx.report["recommendation_available"] = True
            remaining = float(
                (estimate_details or {}).get("estimated_remaining_deficit_mib", 0.0)
            )
            # If the rough estimate cannot reach the safety budget, fall back
            # to the lowest already-tested full-GPU-layer configuration that
            # is known to fit. Never display an unfit extrapolation as safe.
            if remaining > 0 and full_gpu_candidates:
                best = min(
                    full_gpu_candidates,
                    key=lambda item: int(item.get("n_cpu_moe", 0)),
                )
                suggested = _recommended_settings_payload(
                    ctx.recommendation_settings,
                    total_vram_mib=ctx.total_vram,
                    overrides={
                        "n_gpu_layers": int(best["n_gpu_layers"]),
                        "cpu_moe": bool(best["cpu_moe"]),
                        "n_cpu_moe": int(best["n_cpu_moe"]),
                        "moe_cache_size_gib": int(best["moe_cache_size"]) / (1024**3),
                        "moe_cache_cpu_share": float(best["moe_cache_cpu_share"]),
                    },
                )
                ctx.report["recommended_settings"] = suggested
                ctx.report["recommendation_status"] = "measured_profile_fit"
                ctx.report["recommendation_method"] = "known_safe_profile_fallback"
                ctx.report["recommendation_details"] = {
                    **(estimate_details or {}),
                    "fallback_to_measured_safe_profile": True,
                }
                ctx.report["recommendation_reason"] = (
                    "The conservative estimate did not fully cover the measured deficit; "
                    f"using the previously tested safe setting N_CPU_MOE={best['n_cpu_moe']} instead."
                )
                print(
                    "The rough estimate did not cover the full safety deficit; "
                    f"falling back to previously tested safe N_CPU_MOE={best['n_cpu_moe']}."
                )
                print(f"  N_GPU_LAYERS = {_format_gpu_layers(int(best['n_gpu_layers']))}")
                print(ctx.format_recommended_context(ctx.report["recommended_settings"]))
                print(f"  CPU_MOE = {bool(best['cpu_moe'])}")
                print(f"  N_CPU_MOE = {int(best['n_cpu_moe'])}")
                print(f"  MOE_CACHE_SIZE = {int(best['moe_cache_size'])}")
                print(f"  MOE_CACHE_CPU_SHARE = {float(best['moe_cache_cpu_share'])}")
        else:
            if full_gpu_candidates:
                best = min(
                    full_gpu_candidates,
                    key=lambda item: int(item.get("n_cpu_moe", 0)),
                )
                ctx.report["recommended_settings"] = _recommended_settings_payload(
                    ctx.recommendation_settings,
                    total_vram_mib=ctx.total_vram,
                    overrides={
                        "n_gpu_layers": int(best["n_gpu_layers"]),
                        "cpu_moe": bool(best["cpu_moe"]),
                        "n_cpu_moe": int(best["n_cpu_moe"]),
                        "moe_cache_size_gib": int(best["moe_cache_size"]) / (1024**3),
                        "moe_cache_cpu_share": float(best["moe_cache_cpu_share"]),
                    },
                )
                ctx.report["recommendation_available"] = True
                ctx.report["recommendation_status"] = "measured_profile_fit"
                ctx.report["recommendation_method"] = "known_safe_profile_fallback"
                ctx.report["recommendation_reason"] = (
                    f"No reliable intermediate estimate was available; using the previously tested "
                    f"safe setting N_CPU_MOE={best['n_cpu_moe']}. {reason}"
                )
                print(ctx.report["recommendation_reason"])
                print(f"  N_GPU_LAYERS = {_format_gpu_layers(int(best['n_gpu_layers']))}")
                print(ctx.format_recommended_context(ctx.report["recommended_settings"]))
                print(f"  CPU_MOE = {bool(best['cpu_moe'])}")
                print(f"  N_CPU_MOE = {int(best['n_cpu_moe'])}")
            else:
                ctx.report["recommendation_status"] = "needs_more_measurements"
                ctx.report["recommendation_reason"] = reason
                ctx.report["recommendation_details"] = estimate_details
                print(reason)
    print("\nCPU_MOE=True requests all MoE layers on CPU; CPU_MOE=False leaves placement controlled by N_CPU_MOE.")
    print("For overflow, MoE estimates discount expected GPU savings by 25% and reserve one extra offload layer.")
    print("Successful MoE loads use a piecewise curve from adjacent measured N_CPU_MOE settings; each interval can have a different GPU-memory cost.")
    print("With only one sample, CPU-mapped or explicit host-expert bytes divided by N_CPU_MOE provide a conservative upper-bound proxy.")
    print(f"The next-load optimizer preserves at least {VRAM_SAFETY_MARGIN_MIB:,.0f} MiB of observed free VRAM.")
    print("=" * 76)
    return ctx.report
