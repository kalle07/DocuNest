"""Application configuration. Adjust runtime and generation settings here."""

from __future__ import annotations

import os

# llama.cpp native log severity: 0=output, 1=error, 2=warning,
# 3=info, 4=trace, 5=debug. Use 3 for normal initialization messages.
# String aliases supported by llama-cpp-python are also accepted.
VERBOSITY: int | str | bool = 3

# Save captured native llama.cpp load logs as timestamped TXT files.
# Files are written to the project's logs/ directory. Native log lines are
# never printed directly to the console; parameter and VRAM summaries remain.
SAVE_LLAMA_LOAD_LOG = True
LLAMA_LOAD_LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
)

# Model loading modes (resolved to the installed llama-cpp-python enums).
LOAD_MODE = "MMAP_MLOCK"
LAZY_MODE = "AUTO"

# GPU
N_GPU_LAYERS = -1

# KV cache
# llama.cpp expects cache-type names, not numeric bit-width values.
# llama.cpp's public Python Llama constructor accepts GGML type IDs (ints),
# not the readable names. Keep names in config and convert at the API boundary.
# Values are the stable ggml_type enum IDs used by llama.cpp.
KV_CACHE_TYPE_IDS = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "bf16": 30,
}
KV_CACHE_TYPES = frozenset(KV_CACHE_TYPE_IDS)


def kv_cache_type_id(cache_type: str) -> int:
    """Convert a readable KV cache type name to llama.cpp's GGML type ID."""
    try:
        return KV_CACHE_TYPE_IDS[cache_type]
    except (KeyError, TypeError) as exc:
        allowed = ", ".join(sorted(KV_CACHE_TYPES))
        raise ValueError(
            f"KV cache type must be one of: {allowed}. "
            f"Received: {cache_type!r}."
        ) from exc
TYPE_K = "q8_0"
TYPE_V = "q8_0"
KV_UNIFIED = True
OFFLOAD_KQV = True
FLASH_ATTN = True

# MoE CPU offloading
# Force every MoE layer to CPU. This is independent of N_CPU_MOE, which
# controls the requested partial expert-layer offload count.
CPU_MOE = False
N_CPU_MOE = 0

# MoE expert cache (disabled by default; independent of CPU_MOE)
MOE_CACHE_SIZE = 0
MOE_CACHE_CPU_SHARE = 0.0

# CPU threads
N_THREADS = 8

# Speculative decoding (MTP)
ENABLE_SPECULATIVE_MTP = True
MTP_DRAFT_N_MAX = 3
MTP_DRAFT_P_MIN = 0.0

# Thinking
ENABLE_THINKING = False

# Generation
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20
MIN_P = 0.0
MAX_TOKENS = 2048
REPEAT_PENALTY = 1.0
FREQUENCY_PENALTY = 0.0
PRESENCE_PENALTY = 1.5

# Send this many content chunks together to the browser.
STREAM_SEND_EVERY_N_CHUNKS = 3



# VRAM recommendation settings
# Keep at least 512 MiB genuinely free after the estimated model, KV and other
# GPU allocations. The optimizer works from the *currently free* VRAM reading
# when available, so memory already occupied by the desktop is not counted as
# available model capacity.
VRAM_SAFETY_MARGIN_MIB = 512


def validate_config(model_path: str | os.PathLike[str] | None = None) -> None:
    """Validate runtime settings and, when supplied, the selected GGUF file."""
    if model_path is not None:
        from pathlib import Path

        selected_path = Path(model_path).expanduser()
        if selected_path.suffix.lower() != ".gguf":
            raise ValueError(f"Selected model must be a .gguf file: {selected_path}")
        if not selected_path.is_file():
            raise FileNotFoundError(f"Model file not found: {selected_path}")
    if not 0.0 <= MOE_CACHE_CPU_SHARE <= 1.0:
        raise ValueError("MOE_CACHE_CPU_SHARE must be between 0.0 and 1.0.")
    if MOE_CACHE_SIZE < 0:
        raise ValueError("MOE_CACHE_SIZE cannot be negative.")
    for setting_name, cache_type in (("TYPE_K", TYPE_K), ("TYPE_V", TYPE_V)):
        if not isinstance(cache_type, str) or cache_type not in KV_CACHE_TYPES:
            allowed = ", ".join(sorted(KV_CACHE_TYPES))
            raise ValueError(
                f"{setting_name} must be one of: {allowed}. "
                f"Received: {cache_type!r}."
            )
    if not isinstance(KV_UNIFIED, bool):
        raise ValueError("KV_UNIFIED must be a bool.")
    if not isinstance(SAVE_LLAMA_LOAD_LOG, bool):
        raise ValueError("SAVE_LLAMA_LOAD_LOG must be a bool.")
    if not isinstance(LLAMA_LOAD_LOG_DIR, (str, os.PathLike)):
        raise ValueError("LLAMA_LOAD_LOG_DIR must be a path string or PathLike.")
    if isinstance(VERBOSITY, bool):
        pass  # bool is explicitly accepted by the installed Python API.
    elif isinstance(VERBOSITY, int):
        if not 0 <= VERBOSITY <= 5:
            raise ValueError("VERBOSITY integer must be between 0 and 5.")
    elif isinstance(VERBOSITY, str):
        allowed_verbosity_names = {
            "silent", "quiet", "output", "error", "warning", "warn",
            "info", "trace", "debug",
        }
        if VERBOSITY.strip().lower() not in allowed_verbosity_names:
            allowed = ", ".join(sorted(allowed_verbosity_names))
            raise ValueError(
                f"VERBOSITY string must be one of: {allowed}. "
                f"Received: {VERBOSITY!r}."
            )
    else:
        raise ValueError(
            "VERBOSITY must be an integer 0-5, a supported level name, or bool."
        )
    if MAX_TOKENS <= 0:
        raise ValueError("MAX_TOKENS must be positive.")
    if STREAM_SEND_EVERY_N_CHUNKS <= 0:
        raise ValueError("STREAM_SEND_EVERY_N_CHUNKS must be at least 1.")
