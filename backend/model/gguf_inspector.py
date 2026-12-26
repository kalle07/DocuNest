"""Inspect GGUF metadata before allocating model or GPU resources.

This module coordinates metadata normalization and placement estimation.
Tensor payloads are never loaded during inspection.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any, Callable, Mapping

try:
    from gguf_parser import GGUFParser
except ImportError:  # pragma: no cover - depends on the user's environment
    GGUFParser = None  # type: ignore[assignment,misc]

from .gpu_memory import detect_free_vram
from .metadata import (
    _as_int,
    _first_value,
    _format_bytes,
    _is_enabled_metadata_value,
    _iter_metadata_items,
    _plain_value,
    _sequence,
    _tensor_names,
)
from .placement import (
    _INITIAL_CONTEXT_TOKENS,
    _INITIAL_RUNTIME_BUFFER_MIB,
    _INITIAL_SAFETY_MARGIN_MIB,
    _INITIAL_VRAM_GIB,
    _estimate_kv_cache_mib,
    _file_size_gpu_guess,
    _quantized_cache_bytes_per_value,
    estimate_placement_for_context,
)



_GGUF_SCALAR_FORMATS = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}


def _gguf_read_exact(handle, size: int, file_size: int) -> bytes:
    """Read exactly *size* bytes, rejecting malformed offsets and truncation."""
    if size < 0 or size > file_size - handle.tell():
        raise ValueError("GGUF metadata is truncated or contains an invalid length.")
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("GGUF metadata ended unexpectedly while reading its header.")
    return data


def _gguf_read_u32(handle, file_size: int) -> int:
    return struct.unpack("<I", _gguf_read_exact(handle, 4, file_size))[0]


def _gguf_read_u64(handle, file_size: int) -> int:
    return struct.unpack("<Q", _gguf_read_exact(handle, 8, file_size))[0]


def _gguf_skip_value(handle, value_type: int, file_size: int) -> Any:
    """Skip one GGUF value without decoding large tokenizer arrays."""
    scalar = _GGUF_SCALAR_FORMATS.get(value_type)
    if scalar is not None:
        _format, size = scalar
        handle.seek(size, 1)
        if handle.tell() > file_size:
            raise ValueError("GGUF metadata scalar extends beyond the file.")
        return None
    if value_type == 8:  # STRING
        length = _gguf_read_u64(handle, file_size)
        if length > file_size - handle.tell():
            raise ValueError("GGUF metadata string extends beyond the file.")
        handle.seek(length, 1)
        return None
    if value_type == 9:  # ARRAY
        element_type = _gguf_read_u32(handle, file_size)
        count = _gguf_read_u64(handle, file_size)
        if count > 100_000_000:
            raise ValueError("GGUF metadata array declares an unreasonable element count.")
        element = _GGUF_SCALAR_FORMATS.get(element_type)
        if element is not None:
            byte_count = count * element[1]
            if byte_count > file_size - handle.tell():
                raise ValueError("GGUF metadata array extends beyond the file.")
            handle.seek(byte_count, 1)
            return None
        if element_type == 8:
            for _ in range(count):
                length = _gguf_read_u64(handle, file_size)
                if length > file_size - handle.tell():
                    raise ValueError("GGUF metadata string array extends beyond the file.")
                handle.seek(length, 1)
            return None
        raise ValueError(f"Unsupported GGUF array element type: {element_type}.")
    raise ValueError(f"Unsupported GGUF metadata value type: {value_type}.")


def _gguf_read_value(handle, value_type: int, file_size: int) -> Any:
    """Decode one small scalar/string value used by embedder identity."""
    scalar = _GGUF_SCALAR_FORMATS.get(value_type)
    if scalar is not None:
        return struct.unpack("<" + scalar[0], _gguf_read_exact(handle, scalar[1], file_size))[0]
    if value_type == 8:
        length = _gguf_read_u64(handle, file_size)
        if length > min(1_048_576, file_size - handle.tell()):
            raise ValueError("GGUF name/architecture metadata string is unreasonably large.")
        return _gguf_read_exact(handle, length, file_size).decode("utf-8", errors="replace")
    _gguf_skip_value(handle, value_type, file_size)
    return None


def inspect_gguf_header_metadata(
    model_path: str | Path, *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Read GGUF header key/value metadata without walking tensor descriptors.

    Embedder registration needs only the display name, architecture and vector
    dimension. The full chat-model inspector also walks tensor metadata and can
    take a long time on large MoE files; this bounded header reader avoids that
    expensive work and skips large tokenizer arrays without materializing them.
    """
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".gguf":
        raise ValueError("The selected path must be an existing .gguf file.")

    file_size = path.stat().st_size
    metadata: dict[str, Any] = {}
    with path.open("rb") as handle:
        if _gguf_read_exact(handle, 4, file_size) != b"GGUF":
            raise ValueError("The selected file does not have a valid GGUF magic header.")
        version = _gguf_read_u32(handle, file_size)
        if version not in {2, 3}:
            raise ValueError(f"Unsupported GGUF version {version}; expected version 2 or 3.")
        _tensor_count = _gguf_read_u64(handle, file_size)
        metadata_count = _gguf_read_u64(handle, file_size)
        if metadata_count > 1_000_000:
            raise ValueError("GGUF header declares an unreasonable number of metadata fields.")

        capture_keys = {"general.name", "general.architecture", "general.file_type"}
        embedding_values: dict[str, Any] = {}
        report_every = max(1, min(32, metadata_count // 20 or 1))
        if callable(progress_callback):
            progress_callback({
                "stage": "metadata", "metadata_fields_read": 0,
                "metadata_fields_total": metadata_count, "percent": 0.0,
            })

        for index in range(metadata_count):
            key_length = _gguf_read_u64(handle, file_size)
            if key_length > min(1_048_576, file_size - handle.tell()):
                raise ValueError("GGUF metadata key is truncated or unreasonably large.")
            key = _gguf_read_exact(handle, key_length, file_size).decode("utf-8", errors="replace")
            value_type = _gguf_read_u32(handle, file_size)
            if key in capture_keys or key.endswith(".embedding_length") or key == "embedding_length":
                value = _gguf_read_value(handle, value_type, file_size)
                if value is not None:
                    metadata[key] = value
                    if key.endswith(".embedding_length") or key == "embedding_length":
                        embedding_values[key] = value
            else:
                _gguf_skip_value(handle, value_type, file_size)

            if callable(progress_callback) and (index + 1 == metadata_count or (index + 1) % report_every == 0):
                progress_callback({
                    "stage": "metadata",
                    "metadata_fields_read": index + 1,
                    "metadata_fields_total": metadata_count,
                    "percent": (index + 1) * 100.0 / max(metadata_count, 1),
                })

    architecture = metadata.get("general.architecture")
    dimension_key = f"{architecture}.embedding_length" if architecture else "embedding_length"
    dimension = embedding_values.get(dimension_key)
    if dimension is None and embedding_values:
        dimension = next(iter(embedding_values.values()))
    return {
        "model_name_metadata": metadata.get("general.name"),
        "architecture": architecture,
        "embedding_length": _as_int(dimension),
        "quantization": metadata.get("general.file_type"),
        "metadata": metadata,
        "metadata_fields_read": metadata_count,
        "gguf_version": version,
        "tensor_count": _tensor_count,
    }

def inspect_gguf_model(model_path: str | Path) -> dict[str, Any]:
    """Parse GGUF metadata and return model facts plus editable-load defaults.

    No llama.cpp model/context is constructed here. The caller should invoke
    this before unloading any currently loaded model.
    """
    if GGUFParser is None:
        raise RuntimeError(
            "GGUFParser is unavailable. Install the parser dependency with "
            "'python -m pip install gguf-parser', then restart the application."
        )

    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("The selected path must be an existing .gguf file.")

    parser = GGUFParser(str(path))
    parser.parse()
    metadata = getattr(parser, "metadata", None)
    if not isinstance(metadata, Mapping) or not metadata:
        raise RuntimeError("GGUFParser returned empty metadata")

    raw_items = list(_iter_metadata_items(metadata))
    raw_flat = {key: value for key, value in raw_items}
    flat = {key: _plain_value(value) for key, value in raw_items}

    architecture_key, architecture_value = _first_value(flat, ("general.architecture",))
    architecture = str(architecture_value) if architecture_value is not None else None
    architecture_context_key = (
        f"{architecture}.context_length".lower() if architecture else None
    )
    matching_architecture_context = [
        (key, value)
        for key, value in flat.items()
        if architecture_context_key and key.lower() == architecture_context_key
    ]
    if len(matching_architecture_context) == 1:
        context_key, context_value = matching_architecture_context[0]
    else:
        # Only the selected architecture's canonical GGUF context_length key
        # is authoritative. Never substitute another architecture's value,
        # an approximate key, or a runtime measurement.
        context_key, context_value = None, None
    block_key, block_value = _first_value(flat, ("block_count",))
    embedding_key, embedding_value = _first_value(flat, ("embedding_length",))
    head_key, head_value = _first_value(flat, ("attention.head_count",))
    kv_head_key, kv_head_value = _first_value(flat, ("attention.head_count_kv",))
    key_length_key, key_length_value = _first_value(flat, ("attention.key_length",))
    value_length_key, value_length_value = _first_value(flat, ("attention.value_length",))
    expert_key, expert_value = _first_value(
        {key: value for key, value in flat.items() if "expert_used" not in key.lower()},
        ("expert_count", "num_experts", "n_routed_experts", "n_local_experts"),
    )
    expert_used_key, expert_used_value = _first_value(
        flat, ("expert_used_count", "experts_used", "n_expert_used")
    )
    expert_ffn_key, expert_ffn_value = _first_value(flat, ("expert_feed_forward_length",))
    shared_ffn_key, shared_ffn_value = _first_value(flat, ("expert_shared_feed_forward_length",))
    parameter_key, parameter_value = _first_value(
        flat, ("parameter_count", "total_parameters", "model_parameters")
    )
    # Prefer the canonical general.name key; use general.basename only when
    # general.name is absent. Metadata insertion order must not affect priority.
    name_key, name_value = None, None
    for preferred_name_key in ("general.name", "general.basename"):
        for candidate_key, candidate_value in flat.items():
            if candidate_key.casefold() == preferred_name_key:
                name_key, name_value = candidate_key, candidate_value
                break
        if name_key is not None:
            break
    size_label_key, size_label_value = _first_value(flat, ("general.size_label",))
    quant_key, quant_value = _first_value(flat, ("general.file_type",))
    if quant_value is None:
        quant_key, quant_value = _first_value(flat, ("quantization",))

    block_count = _as_int(block_value)
    context_length = _as_int(context_value)
    if context_length is None or context_length < 256:
        raise RuntimeError(
            "GGUF metadata must provide a valid context_length (n_ctx_train) "
            "of at least 256 tokens. No context default or runtime-log fallback is used."
        )
    parameter_count = _as_int(parameter_value)
    expert_count = _as_int(expert_value)
    expert_used = _as_int(expert_used_value)

    # MTP/Next-N is frequently declared as qwen*.nextn_predict_layers rather
    # than a key containing the literal substring "mtp".
    mtp_terms = ("mtp", "multi_token_prediction", "nextn_predict_layers", "next_n_predict_layers")
    mtp_items = [
        (key, value) for key, value in raw_flat.items()
        if any(term in key.lower() for term in mtp_terms)
    ]

    names = _tensor_names(parser)
    mtp_tensor_evidence = [
        name for name in names
        if "mtp" in name.lower() or "multi_token_prediction" in name.lower()
    ][:20]
    moe_expert_tensor_names = [
        name for name in names
        if re.search(r"(?:exps|experts?)", name, re.IGNORECASE)
    ]
    moe_tensor_block_ids = sorted({
        int(match.group(1))
        for name in moe_expert_tensor_names
        if (match := re.search(r"(?:blk|block)\.(\d+)\.", name, re.IGNORECASE))
    })

    architecture_lower = (architecture or "").lower()
    is_moe = bool(
        (expert_count is not None and expert_count > 0)
        or "moe" in architecture_lower
    )

    # The user's two Qwen35MoE models confirm that this architecture's
    # block_count is the MoE-layer count. For other MoE architectures, use
    # explicit expert-bearing tensor block IDs when the parser exposes them.
    if is_moe and architecture_lower == "qwen35moe" and block_count is not None:
        detected_moe_layer_count = block_count
        moe_layer_count_source = "qwen35moe.block_count (confirmed Qwen MoE layout)"
    elif is_moe and moe_tensor_block_ids:
        detected_moe_layer_count = len(moe_tensor_block_ids)
        moe_layer_count_source = "GGUF expert tensor block IDs"
    else:
        detected_moe_layer_count = None
        moe_layer_count_source = None
    mtp_metadata_states = [
        _is_enabled_metadata_value(value) for _, value in mtp_items
    ]
    mtp_metadata_enabled = any(state is True for state in mtp_metadata_states)
    mtp_metadata_unknown = any(state is None for state in mtp_metadata_states)
    mtp_detected = mtp_metadata_enabled or bool(mtp_tensor_evidence)
    mtp_layers_key, mtp_layers_value = _first_value(
        flat, ("nextn_predict_layers", "next_n_predict_layers", "mtp_layer_count")
    )
    mtp_layers = _as_int(mtp_layers_value)
    if mtp_layers is not None and mtp_layers > 0:
        mtp_detected = True

    recurrent_key, recurrent_raw_value = _first_value(
        raw_flat, ("attention.recurrent_layers", "recurrent_layers")
    )
    recurrent_values = _sequence(recurrent_raw_value)
    recurrent_layer_count = (
        sum(bool(value) for value in recurrent_values)
        if recurrent_values is not None else None
    )
    full_attention_layer_count = (
        sum(not bool(value) for value in recurrent_values)
        if recurrent_values is not None else None
    )
    recurrent_total = len(recurrent_values) if recurrent_values is not None else None

    ssm_metadata = {
        key: _plain_value(value)
        for key, value in raw_flat.items()
        if ".ssm." in key.lower() or key.lower().endswith(".ssm")
    }
    is_hybrid = bool(
        (recurrent_total is not None and recurrent_layer_count and full_attention_layer_count)
        or (ssm_metadata and any("full_attention_interval" in key.lower() for key in flat))
    )

    tokenizer_tokens_key, tokenizer_tokens_value = _first_value(
        raw_flat, ("tokenizer.ggml.tokens",)
    )
    # Only inspect the container length; never copy/materialize the potentially
    # 250K+ token list just to calculate vocabulary size.
    try:
        vocabulary_size = len(tokenizer_tokens_value)
    except (TypeError, AttributeError):
        vocabulary_size = None
    has_chat_template = any(
        key.lower().endswith("tokenizer.chat_template")
        and isinstance(value, (str, bytes))
        and bool(value)
        for key, value in raw_flat.items()
    )

    file_size = path.stat().st_size
    # First attempt targets 16K where the model was trained for it. Smaller
    # n_ctx_train values remain the hard upper bound; larger values are not
    # used as the initial context automatically.
    initial_context = min(_INITIAL_CONTEXT_TOKENS, context_length)
    _, full_attention_interval_value = _first_value(
        flat, ("full_attention_interval",)
    )
    full_attention_interval = _as_int(full_attention_interval_value)
    # Use the currently free VRAM reported by either vendor utility when
    # available. Each probe is independent; a failure simply leaves the
    # existing 16 GiB planning fallback in place.
    gpu_memory = detect_free_vram()
    detected_free_vram_mib = gpu_memory.get("free_vram_mib")
    if detected_free_vram_mib is not None:
        initial_vram_gib = min(128.0, float(detected_free_vram_mib) / 1024)
        vram_budget_source = "live_free_vram"
    else:
        initial_vram_gib = _INITIAL_VRAM_GIB
        vram_budget_source = "fallback_estimate"

    file_size_guess = _file_size_gpu_guess(
        file_size_bytes=file_size,
        block_count=block_count,
        is_moe=is_moe,
        moe_layer_count=detected_moe_layer_count,
        moe_layer_count_source=moe_layer_count_source,
        n_ctx=initial_context,
        full_attention_layer_count=full_attention_layer_count,
        full_attention_interval=full_attention_interval,
        attention_head_count=_as_int(head_value),
        attention_head_count_kv=_as_int(kv_head_value),
        embedding_length=_as_int(embedding_value),
        key_length=_as_int(key_length_value),
        value_length=_as_int(value_length_value),
        gpu_vram_gib=initial_vram_gib,
    )
    file_size_guess.update({
        "detected_free_vram_mib": detected_free_vram_mib,
        "vram_budget_source": vram_budget_source,
        "vram_probe_sources": list(gpu_memory.get("sources") or []),
        "vram_probe_gpu_count": int(gpu_memory.get("gpu_count") or 0),
    })
    suggested_n_gpu_layers = int(file_size_guess["suggested_n_gpu_layers"])

    mtp_status_parts: list[str] = []
    if mtp_layers is not None and mtp_layers > 0:
        mtp_status_parts.append(f"Next-N predictor metadata: {mtp_layers} layer(s)")
    if mtp_tensor_evidence:
        mtp_status_parts.append(f"MTP tensor-name evidence: {len(mtp_tensor_evidence)} name(s)")
    if mtp_status_parts:
        mtp_status = "; ".join(mtp_status_parts)
    elif mtp_items and mtp_metadata_unknown:
        mtp_status = "MTP metadata present but value is unknown"
    elif mtp_items:
        mtp_status = "MTP metadata present but disabled"
    else:
        mtp_status = "MTP not detected; absence does not prove unsupported"

    model_parameters_label = (
        f"{parameter_count / 1_000_000_000:.2f}B"
        if parameter_count is not None and parameter_count >= 1_000_000_000
        else f"{parameter_count:,}" if parameter_count is not None else None
    )
    relevant_terms = (
        "architecture", "context_length", "block_count", "embedding_length",
        "attention.head_count", "expert", "parameter_count", "file_type",
        "quantization", "mtp", "nextn", "multi_token_prediction", "name",
        "size_label", "recurrent_layers", ".ssm.", "full_attention_interval",
    )
    relevant_metadata = {
        key: _plain_value(value)
        for key, value in raw_flat.items()
        if any(term in key.lower() for term in relevant_terms)
    }
    if recurrent_values is not None:
        relevant_metadata[recurrent_key or "recurrent_layers"] = {
            "total_layers": recurrent_total,
            "recurrent_or_ssm_layers": recurrent_layer_count,
            "full_attention_layers": full_attention_layer_count,
        }

    return {
        "model_path": str(path),
        "model_name": path.name,
        "model_file_size_bytes": file_size,
        "model_file_size": _format_bytes(file_size),
        "model_name_metadata": str(name_value) if name_value is not None else None,
        "model_name_metadata_key": name_key,
        "model_size_label": str(size_label_value) if size_label_value is not None else None,
        "model_size_label_metadata_key": size_label_key,
        "architecture": architecture,
        "architecture_metadata_key": architecture_key,
        "training_context_length": context_length,
        "initial_context_tokens": initial_context,
        "training_context_metadata_key": context_key,
        "block_count": block_count,
        "block_count_metadata_key": block_key,
        "embedding_length": _as_int(embedding_value),
        "embedding_length_metadata_key": embedding_key,
        "attention_head_count": _as_int(head_value),
        "attention_head_count_metadata_key": head_key,
        "attention_head_count_kv": _as_int(kv_head_value),
        "attention_head_count_kv_metadata_key": kv_head_key,
        "key_length": _as_int(key_length_value),
        "key_length_metadata_key": key_length_key,
        "value_length": _as_int(value_length_value),
        "value_length_metadata_key": value_length_key,
        "parameter_count": parameter_count,
        "parameter_count_label": model_parameters_label,
        "quantization": _plain_value(quant_value) if quant_value is not None else None,
        "quantization_metadata_key": quant_key,
        "is_moe": is_moe,
        "expert_count": expert_count,
        "expert_count_metadata_key": expert_key,
        "expert_used_count": expert_used,
        "expert_used_metadata_key": expert_used_key,
        "expert_ffn_length": _as_int(expert_ffn_value),
        "expert_ffn_metadata_key": expert_ffn_key,
        "expert_shared_ffn_length": _as_int(shared_ffn_value),
        "expert_shared_ffn_metadata_key": shared_ffn_key,
        "moe_layer_count": detected_moe_layer_count,
        "moe_layer_count_source": moe_layer_count_source,
        "moe_layer_block_ids": moe_tensor_block_ids[:256],
        "moe_tensor_evidence_count": len(moe_expert_tensor_names),
        "mtp_detected": mtp_detected,
        "mtp_detection_status": mtp_status,
        "mtp_metadata_present": bool(mtp_items),
        "mtp_metadata_value_unknown": mtp_metadata_unknown,
        "mtp_layers": mtp_layers,
        "mtp_layers_metadata_key": mtp_layers_key,
        "mtp_evidence": [
            {"key": key, "value": _plain_value(value)}
            for key, value in mtp_items[:12]
        ] + [{"tensor": name} for name in mtp_tensor_evidence[:12]],
        "is_hybrid": is_hybrid,
        "recurrent_layers_total": recurrent_total,
        "recurrent_layer_count": recurrent_layer_count,
        "full_attention_layer_count": full_attention_layer_count,
        "full_attention_interval": full_attention_interval,
        "recurrent_layers_metadata_key": recurrent_key,
        "ssm_metadata": ssm_metadata,
        "vocabulary_size": vocabulary_size,
        "vocabulary_metadata_key": tokenizer_tokens_key,
        "has_chat_template": has_chat_template,
        "file_size_gpu_guess": file_size_guess,
        "metadata_summary": relevant_metadata,
        "defaults": {
            "gpu_vram_gib": float(file_size_guess["assumed_vram_gib"]),
            "n_ctx": initial_context,
            "n_gpu_layers": suggested_n_gpu_layers,
            "type_k": "q8_0",
            "type_v": "q8_0",
            "kv_unified": True,
            "offload_kqv": True,
            "cpu_moe": False,
            "n_cpu_moe": int(file_size_guess["suggested_n_cpu_moe"]),
            "moe_cache_size_gib": 0.0,
            "moe_cache_cpu_share": 0.0,
            "enable_speculative_mtp": mtp_detected,
            "mtp_draft_n_max": 3 if mtp_detected else 0,
            "mtp_draft_p_min": 0.0,
        },
    }
