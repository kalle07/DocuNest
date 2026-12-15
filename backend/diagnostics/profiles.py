"""Identity, persistence and sample bookkeeping for GPU allocation profiles.

This module owns the on-disk profile format. Model-specific recommendation
algorithms remain in :mod:`backend.diagnostics`.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..config import (
    CPU_MOE,
    FLASH_ATTN,
    KV_UNIFIED,
    LAZY_MODE,
    LOAD_MODE,
    MOE_CACHE_SIZE,
    OFFLOAD_KQV,
    TYPE_K,
    TYPE_V,
    VRAM_SAFETY_MARGIN_MIB,
)

from ..storage.paths import APP_DATA_DIR

_PROFILE_VERSION = 1
_BUNDLED_PROFILE_PATH = Path(__file__).resolve().parents[1] / "vram_profiles.json"
_DEFAULT_PROFILE_PATH = APP_DATA_DIR / "vram_profiles.json"


def _seed_user_profile_file() -> None:
    """Copy the packaged default to writable user data on first launch."""
    try:
        _DEFAULT_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not _DEFAULT_PROFILE_PATH.exists() and _BUNDLED_PROFILE_PATH.is_file():
            shutil.copy2(_BUNDLED_PROFILE_PATH, _DEFAULT_PROFILE_PATH)
    except OSError:
        # Profile persistence is diagnostic; failure must not prevent model load.
        pass


_seed_user_profile_file()


def _normalise_path(value: str) -> str:
    """Normalize Windows and POSIX paths for stable profile matching."""
    return value.strip().replace("/", "\\").lower()


def _profile_identity(
    *,
    architecture: str | None,
    model_params: str | None,
    block_count: int | None,
    expert_count: int | None,
    device_name: str | None,
    total_vram: float | None,
    model_path: str | os.PathLike[str] | None = None,
    runtime_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fields that must match before two measured loads are comparable."""
    settings = runtime_settings or {}
    return {
        "model_path": _normalise_path(os.fspath(model_path)) if model_path else "unknown",
        "architecture": architecture or "unknown",
        "model_params": model_params or "unknown",
        "block_count": block_count,
        "expert_count": expert_count,
        "gpu_name": (device_name or "unknown").lower(),
        "total_vram_mib": round(total_vram) if total_vram is not None else None,
        "n_ctx": int(settings["n_ctx"]),
        "training_context_length": int(settings["training_context_length"]),
        "type_k": str(settings.get("type_k", TYPE_K)),
        "type_v": str(settings.get("type_v", TYPE_V)),
        "kv_unified": bool(settings.get("kv_unified", KV_UNIFIED)),
        "load_mode": LOAD_MODE,
        "lazy_mode": LAZY_MODE,
        "offload_kqv": bool(OFFLOAD_KQV),
        "flash_attn": bool(FLASH_ATTN),
        "cpu_moe": bool(settings.get("cpu_moe", CPU_MOE)),
        "moe_cache_size": int(settings.get("moe_cache_size", MOE_CACHE_SIZE)),
    }


def _load_profiles(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict) or data.get("version") != _PROFILE_VERSION:
        return []
    profiles = data.get("profiles", [])
    return [item for item in profiles if isinstance(item, dict)] if isinstance(profiles, list) else []


def _read_profile_data(path: Path) -> dict[str, Any]:
    """Read the shared profile document while tolerating missing/old files."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": _PROFILE_VERSION, "profiles": [], "dense_profiles": []}
    if not isinstance(data, dict) or data.get("version") != _PROFILE_VERSION:
        return {"version": _PROFILE_VERSION, "profiles": [], "dense_profiles": []}
    return {
        "version": _PROFILE_VERSION,
        "profiles": data.get("profiles", []) if isinstance(data.get("profiles"), list) else [],
        "dense_profiles": data.get("dense_profiles", [])
        if isinstance(data.get("dense_profiles"), list) else [],
    }


def _write_profile_data(path: Path, payload: dict[str, Any]) -> bool:
    """Atomically persist measurements; never fail model loading on I/O errors."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temporary_path = Path(handle.name)
        temporary_path.replace(path)
        return True
    except OSError:
        return False


def _save_profiles(path: Path, profiles: list[dict[str, Any]]) -> bool:
    """Save MoE profiles without discarding dense-model calibration samples."""
    payload = _read_profile_data(path)
    payload["profiles"] = profiles[-100:]
    return _write_profile_data(path, payload)


def _load_dense_profiles(path: Path) -> list[dict[str, Any]]:
    return _read_profile_data(path)["dense_profiles"]


def _save_dense_profiles(path: Path, profiles: list[dict[str, Any]]) -> bool:
    """Save dense samples without discarding the existing MoE profile data."""
    payload = _read_profile_data(path)
    payload["dense_profiles"] = profiles[-100:]
    return _write_profile_data(path, payload)


def _same_identity(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Match all known identity fields; unknown model parameter counts are wildcards."""
    for key, value in right.items():
        stored = left.get(key)
        if key == "model_params" and (stored == "unknown" or value == "unknown"):
            continue
        if stored != value:
            return False
    return True


def _record_profile(
    profiles: list[dict[str, Any]],
    identity: dict[str, Any],
    sample: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replace the previous measurement for this exact discrete setting."""
    updated = [
        item for item in profiles
        if not (
            _same_identity(item.get("identity", {}), identity)
            and item.get("n_cpu_moe") == sample["n_cpu_moe"]
            and item.get("n_gpu_layers") == sample["n_gpu_layers"]
        )
    ]
    updated.append({"identity": identity, **sample})
    return updated[-100:]


def _gpu_requirement(sample: dict[str, Any]) -> float:
    return (
        float(sample["gpu_model_mib"])
        + float(sample["moe_cache_mib"])
        + float(sample["kv_mib"])
        + float(sample["other_gpu_mib"])
    )


def _profile_headroom(sample: dict[str, Any]) -> tuple[float | None, float | None]:
    required = _gpu_requirement(sample)
    total_vram = sample.get("total_vram_mib")
    free_before = sample.get("free_before_mib")
    physical = (
        float(total_vram) - required - VRAM_SAFETY_MARGIN_MIB
        if total_vram is not None else None
    )
    live = (
        float(free_before) - required - VRAM_SAFETY_MARGIN_MIB
        if free_before is not None and float(free_before) > 0 else None
    )
    return physical, live


def _profile_fits(sample: dict[str, Any]) -> bool:
    physical, live = _profile_headroom(sample)
    if physical is None or physical < 0:
        return False
    # A zero free-VRAM reading is not used as the clean-start budget: it can
    # include a previously resident model. Non-zero readings are useful
    # confirmation of the actual environment in which that sample loaded.
    return live is None or live >= 0


def _hydrate_profile_cpu_mapped_values(
    profiles: list[dict[str, Any]],
    current_sample: dict[str, Any],
) -> list[dict[str, Any]]:
    """Backfill CPU-mapped bytes in older profiles from a same-model total.

    Earlier profile versions stored GPU model-buffer bytes but not
    ``CPU_Mapped model buffer`` bytes. When a new load of the *same profile
    identity* supplies both measurements, the combined model-buffer total is
    approximately invariant while tensors move between GPU and CPU mapping.
    That lets us reconstruct the missing CPU-mapped value for old samples:

        old CPU-mapped = current (GPU + CPU-mapped) - old GPU

    This is marked as inferred and is only used when it is non-negative.
    """
    current_cpu_mapped = current_sample.get("cpu_mapped_mib")
    if current_cpu_mapped is None or float(current_cpu_mapped) <= 0:
        return profiles

    current_total = (
        float(current_sample.get("gpu_model_mib", 0.0))
        + float(current_cpu_mapped)
    )
    if current_total <= 0:
        return profiles

    for item in profiles:
        if item.get("cpu_mapped_mib") is not None:
            continue
        inferred = current_total - float(item.get("gpu_model_mib", 0.0))
        if inferred >= 0:
            item["cpu_mapped_mib"] = round(inferred, 2)
            item["cpu_mapped_inferred_from_same_model_total"] = True
    return profiles


def _record_dense_sample(
    profiles: list[dict[str, Any]],
    identity: dict[str, Any],
    sample: dict[str, Any],
) -> list[dict[str, Any]]:
    """Keep recent context/allocation measurements for one dense model identity."""
    updated = [
        item for item in profiles
        if not _same_identity(item.get("identity", {}), identity)
    ]
    matching = next(
        (
            item for item in profiles
            if _same_identity(item.get("identity", {}), identity)
        ),
        None,
    )
    samples = list(matching.get("samples", [])) if matching else []
    samples = [
        item for item in samples
        if not (
            item.get("context") == sample["context"]
            and item.get("n_gpu_layers") == sample["n_gpu_layers"]
        )
    ]
    samples.append(sample)
    updated.append({"identity": identity, "samples": samples[-12:]})
    return updated[-100:]
