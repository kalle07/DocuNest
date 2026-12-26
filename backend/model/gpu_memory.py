"""Best-effort GPU free-memory probes for initial GGUF placement estimates."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Mapping
from typing import Any

_MIB = 1024 * 1024
_PROBE_TIMEOUT_SECONDS = 1


def _run(command: list[str]) -> str:
    """Run an optional GPU utility without exposing its errors to the UI."""
    return subprocess.check_output(
        command,
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=_PROBE_TIMEOUT_SECONDS,
    )


def _nvidia_free_vram() -> tuple[int, int] | None:
    """Return (free MiB, GPU count) from NVIDIA's nvidia-smi, when available."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None

    output = _run([
        executable,
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ])
    values: list[int] = []
    for line in output.splitlines():
        value = line.strip()
        if not value:
            continue
        try:
            free_mib = int(value)
        except ValueError:
            # Skip unsupported / N/A device rows without discarding valid GPUs.
            continue
        if free_mib >= 0:
            values.append(free_mib)

    return (sum(values), len(values)) if values else None


def _numeric_bytes(value: Any) -> int | None:
    """Convert a ROCm memory field to a byte count."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 else None
    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if not value:
            return None
        try:
            parsed = int(value, 0)
        except ValueError:
            try:
                parsed = int(value)
            except ValueError:
                return None
        return parsed if parsed >= 0 else None
    return None


def _normalized_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


_TOTAL_KEYS = {
    "vramtotalmemoryb",
    "vramtotal",
    "totalvram",
    "vramtotalmemory",
}
_USED_KEYS = {
    "vramtotalusedmemoryb",
    "vramused",
    "usedvram",
    "vramusedmemory",
}


def _rocm_device_memory(node: Mapping[str, Any]) -> tuple[int, int] | None:
    """Read one ROCm card's (total bytes, used bytes), if both are present."""
    values = {_normalized_key(key): value for key, value in node.items()}
    total = used = None
    for key in _TOTAL_KEYS:
        if key in values:
            total = _numeric_bytes(values[key])
            if total is not None:
                break
    for key in _USED_KEYS:
        if key in values:
            used = _numeric_bytes(values[key])
            if used is not None:
                break
    if total is None or used is None or total < used:
        return None
    return total, used


def _collect_rocm_devices(data: Any) -> list[tuple[int, int]]:
    """Collect per-card memory fields from known and nested ROCm JSON layouts."""
    devices: list[tuple[int, int]] = []

    def visit(node: Any) -> None:
        if isinstance(node, Mapping):
            memory = _rocm_device_memory(node)
            if memory is not None:
                devices.append(memory)
                return
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(data)
    return devices


def _amd_free_vram() -> tuple[int, int] | None:
    """Return (free MiB, GPU count) from AMD's rocm-smi, when available."""
    executable = shutil.which("rocm-smi")
    if not executable:
        return None

    output = _run([
        executable,
        "--showmeminfo",
        "vram",
        "--json",
    ])
    devices = _collect_rocm_devices(json.loads(output))
    if not devices:
        return None

    free_bytes = sum(max(0, total - used) for total, used in devices)
    return free_bytes // _MIB, len(devices)


def detect_free_vram() -> dict[str, Any]:
    """Probe NVIDIA and AMD independently and combine successful readings.

    Each vendor probe is optional. A missing executable, unsupported output,
    timeout, or command failure is silently ignored so the other vendor can
    still contribute its reading.
    """
    readings: list[tuple[str, int, int]] = []
    for name, probe in (("NVIDIA (nvidia-smi)", _nvidia_free_vram), ("AMD (rocm-smi)", _amd_free_vram)):
        try:
            result = probe()
        except Exception:
            # GPU utilities are best-effort only; never block GGUF inspection.
            continue
        if result is None:
            continue
        free_mib, gpu_count = result
        if free_mib >= 0 and gpu_count > 0:
            readings.append((name, free_mib, gpu_count))

    total_free_mib = sum(item[1] for item in readings)
    if not readings or total_free_mib <= 0:
        return {
            "free_vram_mib": None,
            "gpu_count": 0,
            "sources": [],
        }

    return {
        "free_vram_mib": total_free_mib,
        "gpu_count": sum(item[2] for item in readings),
        "sources": [item[0] for item in readings],
    }
