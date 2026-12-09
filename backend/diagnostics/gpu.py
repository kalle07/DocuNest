"""Parse GPU, device and model-allocation facts from llama.cpp logs."""

from __future__ import annotations

import re

def _numeric_values(text: str, pattern: str) -> list[float]:
    return [float(value) for value in re.findall(pattern, text, re.IGNORECASE)]


def _sum_mib(text: str, pattern: str) -> float:
    return sum(_numeric_values(text, pattern))


def _last_int(text: str, pattern: str) -> int | None:
    matches = re.findall(pattern, text, re.IGNORECASE)
    return int(matches[-1]) if matches else None


def _max_per_cuda_device(text: str, pattern: str) -> float:
    """Use the largest reservation per CUDA device, not repeated reserve passes."""
    values: dict[str, float] = {}
    for device, raw_value in re.findall(pattern, text, re.IGNORECASE):
        values[device] = max(values.get(device, 0.0), float(raw_value))
    return sum(values.values())


def _device_info(text: str) -> tuple[float | None, float | None, str | None]:
    """Return total free VRAM, total VRAM, and the CUDA device name."""
    free_by_device: dict[str, float] = {}
    names: dict[str, str] = {}
    pattern = (
        r"using device CUDA(\d+)\s*\((.*?)\).*?[-]\s*"
        r"([\d.]+)\s*MiB free"
    )
    for device, raw_name, raw_free in re.findall(pattern, text, re.IGNORECASE):
        free_by_device[device] = float(raw_free)
        names[device] = raw_name.strip()

    total_match = re.search(r"Total VRAM:\s*([\d.]+)\s*MiB", text, re.IGNORECASE)
    total_vram = float(total_match.group(1)) if total_match else None
    free_vram = sum(free_by_device.values()) if free_by_device else None
    device_name = ", ".join(names[key] for key in sorted(names)) or None
    return free_vram, total_vram, device_name


def _model_parameter_label(text: str) -> str | None:
    match = re.search(r"model params\s*=\s*([\d.]+\s*[BKMT]?)", text, re.IGNORECASE)
    if match:
        return re.sub(r"\s+", "", match.group(1)).lower()

    value = _last_int(text, r"\bgeneral\.parameter_count\b[^\n=]*=\s*(\d+)")
    return str(value) if value is not None else None
