"""Compatibility facade for llama.cpp diagnostics and VRAM recommendations.

Implementation is grouped by responsibility in this package.
Existing imports from :mod:`backend.diagnostics` remain supported.
"""

from __future__ import annotations

from ..config import (
    CPU_MOE,
    KV_UNIFIED,
    LAZY_MODE,
    MOE_CACHE_CPU_SHARE,
    MOE_CACHE_SIZE,
    N_CPU_MOE,
    N_GPU_LAYERS,
    OFFLOAD_KQV,
    TYPE_K,
    TYPE_V,
    VRAM_SAFETY_MARGIN_MIB,
)
from ..model_load_profiles import CHAT_LOAD_MODE_NAME

from .dense import (
    _CONTEXT_ALIGNMENT,
    _CONTEXT_GROWTH_SAFETY_FACTOR,
    _DENSE_MIN_CONTEXT_TOKENS,
    _DENSE_TARGET_HEADROOM_AFTER_MARGIN_MIB,
    _dense_context_growth_rate,
    _estimate_dense_context,
)
from .gpu import (
    _device_info,
    _last_int,
    _max_per_cuda_device,
    _model_parameter_label,
    _numeric_values,
    _sum_mib,
)
from .logs import (
    extract_backend_events,
    _parse_kv_cache_allocations,
    _runtime_kv_type_echoes,
    _runtime_setting_echoes,
    _normalise_runtime_value,
    _enum_argument_description,
    _kv_argument_description,
    _runtime_echo_status,
    format_model_parameter_check,
)
from .moe import (
    _MOE_ESTIMATE_EXTRA_LAYER_BUFFER,
    _MOE_ESTIMATE_LAYER_COST_FACTOR,
    _MOE_ESTIMATE_NO_MEASUREMENT_RATIO,
    _MOE_OPTIMIZE_TARGET_HEADROOM_AFTER_MARGIN_MIB,
    _build_piecewise_moe_gpu_cost_curve,
    _compatible_moe_profiles,
    _conservative_moe_recommendation,
    _estimate_observed_moe_layer_saving,
    _moe_headroom_optimization_recommendation,
    _piecewise_cost_for_added_offload_layer,
    _piecewise_cost_for_returned_layer,
)
from .profiles import (
    _DEFAULT_PROFILE_PATH,
    _PROFILE_VERSION,
    _normalise_path,
    _profile_identity,
    _load_profiles,
    _read_profile_data,
    _write_profile_data,
    _save_profiles,
    _load_dense_profiles,
    _save_dense_profiles,
    _same_identity,
    _record_profile,
    _gpu_requirement,
    _profile_headroom,
    _profile_fits,
    _profile_load_count,
    _dense_profile_load_count,
    _hydrate_profile_cpu_mapped_values,
    _record_dense_sample,
)
from .recommendations import (
    estimate_optimal_parameters,
    recalculate_placement_for_context_increase,
)
from .settings import (
    _as_positive_int,
    _format_gpu_layers,
    _recommended_settings_payload,
)
