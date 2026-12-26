"""GGUF model loading, configurable diagnostics, and optional MTP initialization."""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, Any

import llama_cpp
from llama_cpp import Llama

from ..config import (
    CPU_MOE, ENABLE_SPECULATIVE_MTP, KV_UNIFIED, LAZY_MODE,
    MOE_CACHE_CPU_SHARE, MOE_CACHE_SIZE,
    MTP_DRAFT_N_MAX, MTP_DRAFT_P_MIN, N_CPU_MOE, N_GPU_LAYERS,
    LLAMA_LOAD_LOG_DIR, N_THREADS, OFFLOAD_KQV, SAVE_LLAMA_LOAD_LOG,
    TYPE_K, TYPE_V, VERBOSITY, KV_CACHE_TYPE_IDS, kv_cache_type_id,
)
from ..diagnostics.logs import extract_backend_events, format_model_parameter_check
from ..model_load_profiles import build_chat_model_load_options
from ..diagnostics.recommendations import estimate_optimal_parameters


class _LlamaLogCapture(logging.Handler):
    """Capture Python-bridged llama.cpp log records for one model load.

    llama-cpp-python can forward native callbacks through its ``llama_cpp``
    logger. Those records may use a StreamHandler whose stream was bound before
    the file-descriptor redirection below, so redirecting fd 1/2 alone is not
    sufficient. A temporary handler captures those records without changing
    the logger's level, existing handlers, or propagation settings.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.NOTSET)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:
            self.handleError(record)
            return
        self.lines.extend(line for line in message.splitlines() if line.strip())


def _attach_llama_log_capture(
) -> tuple[_LlamaLogCapture, list[logging.Logger]]:
    """Attach a temporary capture handler to llama-cpp-python loggers.

    Normal child loggers propagate to ``llama_cpp``. Also attach directly to
    existing non-propagating descendants so custom llama-cpp-python logging
    configurations remain measurable.
    """
    capture = _LlamaLogCapture()
    namespace_logger = logging.getLogger("llama_cpp")
    targets = [namespace_logger]
    for name, candidate in logging.root.manager.loggerDict.items():
        if (
            isinstance(candidate, logging.Logger)
            and name.startswith("llama_cpp.")
            and not candidate.propagate
        ):
            targets.append(candidate)

    for logger in targets:
        logger.addHandler(capture)
    return capture, targets


def _merge_captured_log_lines(
    file_descriptor_lines: list[str],
    python_logger_lines: list[str],
) -> list[str]:
    """Merge fd and Python-logger captures without double-counting echoes.

    The two channels can contain the same message when a logger handler writes
    to a redirected stream and also propagates its LogRecord. Keep the maximum
    occurrence count per exact line, preserving the fd-capture order and then
    appending logger-only messages in their original order.
    """
    remaining = Counter(file_descriptor_lines)
    merged = list(file_descriptor_lines)
    for line in python_logger_lines:
        if remaining[line] > 0:
            remaining[line] -= 1
        else:
            merged.append(line)
    return merged


class SpeculativeMTPInitializationError(RuntimeError):
    """Raised when native llama.cpp construction fails with MTP enabled."""


def build_model_kwargs(
    model_path: str | os.PathLike[str],
    runtime_settings: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build llama-cpp-python initialization arguments for a selected GGUF.

    ``runtime_settings`` contains the values chosen from the inspected GGUF.
    Context size is mandatory and has no global fallback; other options retain
    their configured defaults when omitted.
    """
    selected_path = os.fspath(model_path)
    settings = runtime_settings or {}
    if "n_ctx" not in settings:
        raise ValueError("n_ctx must be supplied explicitly from GGUF metadata.")
    if "training_context_length" not in settings:
        raise ValueError("training_context_length (GGUF n_ctx_train) is required; no context fallback is used.")
    try:
        selected_context = int(settings["n_ctx"])
        training_context_limit = int(settings["training_context_length"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("n_ctx and training_context_length must be valid integers.") from exc
    if training_context_limit < 256:
        raise ValueError("GGUF n_ctx_train must be at least 256; no context fallback is used.")
    if selected_context < 256 or selected_context > training_context_limit:
        raise ValueError(
            f"N_CTX must be between 256 and the GGUF maximum n_ctx_train "
            f"({training_context_limit:,}); received {selected_context:,}."
        )

    def option(name: str, default: object) -> object:
        return settings.get(name, default)

    type_k = str(option("type_k", TYPE_K))
    type_v = str(option("type_v", TYPE_V))
    # CPU_MOE means force all MoE layers to CPU. It is independent of
    # N_CPU_MOE (partial offload count) and the expert-cache settings.
    cpu_moe = bool(option("cpu_moe", CPU_MOE))
    n_cpu_moe = int(option("n_cpu_moe", N_CPU_MOE))
    moe_cache_size_gib = float(
        option("moe_cache_size_gib", MOE_CACHE_SIZE / 1024**3)
    )
    moe_cache_cpu_share = float(
        option("moe_cache_cpu_share", MOE_CACHE_CPU_SHARE)
    )
    return {
        "model_path": selected_path,
        "n_gpu_layers": int(option("n_gpu_layers", N_GPU_LAYERS)),
        "n_ctx": selected_context,
        # llama-cpp-python's C API expects integer GGMLType IDs here.
        # Keep the human-readable names in config/diagnostics, convert only
        # at the constructor boundary.
        "type_k": kv_cache_type_id(type_k),
        "type_v": kv_cache_type_id(type_v),
        "kv_unified": bool(option("kv_unified", KV_UNIFIED)),
        "offload_kqv": bool(option("offload_kqv", OFFLOAD_KQV)),
        "cpu_moe": cpu_moe,
        "n_cpu_moe": n_cpu_moe,
        "moe_cache_size": int(moe_cache_size_gib * 1024**3),
        "moe_cache_cpu_share": moe_cache_cpu_share,
        "n_threads": N_THREADS,
        # Resolve both loading policies from the installed llama-cpp-python
        # enum namespaces. These are separate constructor parameters.
        **build_chat_model_load_options(llama_cpp),
        "lazy_mode": getattr(
            llama_cpp.llama_lazy_mode,
            f"LLAMA_LAZY_MODE_{LAZY_MODE}",
        ),
        # Keep native logging enabled so messages can be saved and checked.
        "verbose": True,
        "verbosity": VERBOSITY,
        # Do not set chat_format: use the GGUF-embedded chat template.
    }


def _save_native_load_log(
    clean_lines: list[str],
    *,
    log_dir: str | os.PathLike[str] | None = None,
    enabled: bool | None = None,
) -> Path | None:
    """Save captured native llama.cpp output to a timestamped text file."""
    if enabled is None:
        enabled = SAVE_LLAMA_LOAD_LOG
    if not enabled:
        return None
    if log_dir is None:
        log_dir = LLAMA_LOAD_LOG_DIR

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = directory / f"llama_load_{timestamp}.txt"
    content = "\n".join(clean_lines)
    if content:
        content += "\n"

    log_path.write_text(content, encoding="utf-8", newline="\n")
    return log_path


def _verbosity_description(value: int | str | bool) -> str:
    """Describe the configured native llama.cpp log severity."""
    names = {
        0: "OUTPUT",
        1: "ERROR",
        2: "WARNING",
        3: "INFO",
        4: "TRACE",
        5: "DEBUG",
    }
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value} ({names.get(value, 'UNKNOWN')})"
    return repr(value)


def load_model_with_diagnostics(
    model_kwargs: dict,
    *,
    runtime_settings: dict[str, object] | None = None,
    quiet_on_error: bool = False,
    analysis_callback: Callable[[dict[str, Any]], None] | None = None,
    model_info: dict[str, Any] | None = None,
) -> Llama:
    """Load the model, save native logs, and print concise diagnostics."""

    if runtime_settings is None:
        raise ValueError("Inspected GGUF runtime settings are required before model loading.")
    training_context_limit = runtime_settings.get("training_context_length")
    if not isinstance(training_context_limit, int) or training_context_limit < 256:
        raise ValueError("Valid GGUF n_ctx_train metadata is required before model loading.")
    selected_context = int(model_kwargs.get("n_ctx", 0))
    if selected_context < 256 or selected_context > training_context_limit:
        raise ValueError(
            f"N_CTX {selected_context:,} exceeds the valid GGUF n_ctx_train "
            f"limit {training_context_limit:,}."
        )

    print("\nLoading model...")

    with tempfile.TemporaryFile(mode="w+b") as log_file:
        if sys.stdout is not None:
            sys.stdout.flush()
        if sys.stderr is not None:
            sys.stderr.flush()

        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
        original_python_stdout = sys.stdout
        original_python_stderr = sys.stderr
        python_capture_stream = os.fdopen(
            os.dup(log_file.fileno()),
            "w",
            encoding="utf-8",
            errors="replace",
            buffering=1,
        )
        llama_log_capture, captured_loggers = _attach_llama_log_capture()

        model = None
        load_error = None

        try:
            # Native C writes use the process file descriptors. Python-level
            # writes use sys.stdout/sys.stderr objects, which may have been
            # bound to the persistent runtime log before fd redirection. Route
            # both paths into this per-load file so they cannot leak into, or
            # be confused with, earlier embedder/reranker/chat load sessions.
            os.dup2(log_file.fileno(), 1)
            os.dup2(log_file.fileno(), 2)
            sys.stdout = python_capture_stream
            sys.stderr = python_capture_stream

            try:
                model = Llama(**model_kwargs)
            except Exception as exc:
                load_error = exc

        finally:
            try:
                python_capture_stream.flush()
            finally:
                sys.stdout = original_python_stdout
                sys.stderr = original_python_stderr
                os.dup2(saved_stdout, 1)
                os.dup2(saved_stderr, 2)
                os.close(saved_stdout)
                os.close(saved_stderr)
                python_capture_stream.close()
                for logger in captured_loggers:
                    logger.removeHandler(llama_log_capture)
                llama_log_capture.close()

        log_file.seek(0)
        log_text = log_file.read().decode("utf-8", errors="replace")

    # Native output can arrive through C file descriptors or through the
    # Python logging callback used by llama-cpp-python. Merge both captures
    # for this constructor invocation only; never parse the accumulated app
    # runtime log, which may contain older chat/embedder/reranker sessions.
    fd_lines = extract_backend_events(log_text)
    logger_text = "\n".join(llama_log_capture.lines)
    logger_lines = extract_backend_events(logger_text)
    captured_lines = _merge_captured_log_lines(fd_lines, logger_lines)

    # Extract every captured message. VERBOSITY controls what llama.cpp emits;
    # the complete per-load output is saved to a TXT file, never printed raw.
    clean_lines = []
    for line in captured_lines:
        line = re.sub(r"^[\x00-\x1f]+", "", line).strip()
        if line:
            clean_lines.append(line)

    # Save native output before propagating a failed MTP attempt so its
    # initialization diagnostics remain available without a second load.
    try:
        log_path = _save_native_load_log(clean_lines)
    except OSError as exc:
        log_path = None
        print(f"WARNING: Could not save native llama.cpp load log: {exc}")

    # Failed MTP attempts skip the success-style console summary; their
    # complete native output has already been saved above.
    if load_error is not None and quiet_on_error:
        if log_path is not None:
            print(f"Failed MTP attempt log saved: {log_path}")
        raise load_error

    log_source_label = "captured llama.cpp load log"

    # Raw native lines are never printed. Parameter verification and VRAM
    # analysis still inspect the complete captured log.
    print("\n" + "=" * 65)
    print("IMPORTANT LLAMA.CPP DIAGNOSTICS")
    print("=" * 65)
    print(f"Native verbosity: {_verbosity_description(VERBOSITY)}")
    captured_log_text = "\n".join(clean_lines)
    for line in format_model_parameter_check(
        model_kwargs,
        captured_log_text,
        log_source_label=log_source_label,
        include_matched_lines=False,
    ):
        print(line)

    print("-" * 65)
    if log_path is not None:
        print(f"Native llama.cpp load log saved: {log_path}")
    else:
        print("Native llama.cpp load-log saving is disabled.")
    print("=" * 65)

    # Print estimates on every initialization attempt, even when loading
    # fails. Partial logs may still provide useful allocation information.
    cache_names = {value: name for name, value in KV_CACHE_TYPE_IDS.items()}
    active_settings = dict(runtime_settings or {})
    active_settings.setdefault("load_succeeded", load_error is None and model is not None)
    active_settings["n_ctx"] = int(model_kwargs["n_ctx"])
    active_settings.setdefault("n_gpu_layers", model_kwargs.get("n_gpu_layers", N_GPU_LAYERS))
    active_settings.setdefault("type_k", cache_names.get(model_kwargs.get("type_k"), TYPE_K))
    active_settings.setdefault("type_v", cache_names.get(model_kwargs.get("type_v"), TYPE_V))
    active_settings.setdefault("kv_unified", model_kwargs.get("kv_unified", KV_UNIFIED))
    active_settings.setdefault("cpu_moe", model_kwargs.get("cpu_moe", CPU_MOE))
    active_settings.setdefault("n_cpu_moe", model_kwargs.get("n_cpu_moe", N_CPU_MOE))
    active_settings.setdefault("moe_cache_size", model_kwargs.get("moe_cache_size", MOE_CACHE_SIZE))
    active_settings.setdefault(
        "moe_cache_cpu_share",
        model_kwargs.get("moe_cache_cpu_share", MOE_CACHE_CPU_SHARE),
    )
    load_report = estimate_optimal_parameters(
        clean_lines,
        model_path=model_kwargs.get("model_path"),
        runtime_settings=active_settings,
        model_info=model_info,
    )
    if isinstance(load_report, dict):
        load_report["native_log_path"] = str(log_path) if log_path is not None else None
        load_report["load_succeeded"] = load_error is None and model is not None
        load_report["load_error"] = (
            f"{type(load_error).__name__}: {load_error}" if load_error is not None else None
        )
        if analysis_callback is not None:
            try:
                analysis_callback(load_report)
            except Exception as callback_error:
                print(
                    "WARNING: Could not publish measured load analysis: "
                    f"{type(callback_error).__name__}: {callback_error}"
                )

    if load_error is not None:
        raise load_error

    if model is None:
        raise RuntimeError("Model initialization failed.")

    return model


def load_model_with_optional_mtp(
    model_kwargs: dict,
    *,
    enable_speculative_mtp: bool | None = None,
    mtp_draft_n_max: int | None = None,
    mtp_draft_p_min: float | None = None,
    runtime_settings: dict[str, object] | None = None,
    analysis_callback: Callable[[dict[str, Any]], None] | None = None,
    mtp_status_callback: Callable[[str, str | None], None] | None = None,
    model_info: dict[str, Any] | None = None,
) -> Llama:
    """Load once, optionally enabling MTP during that single initialization.

    Preflight incompatibilities (missing classes or invalid SpecConfig) fall
    back to one ordinary load because no model construction has started yet.
    If the actual MTP-enabled Llama constructor fails, do not retry: llama.cpp
    may already have loaded the main model weights before MTP initialization
    failed, so an automatic normal retry would load the model a second time.
    """

    mtp_enabled = (
        ENABLE_SPECULATIVE_MTP
        if enable_speculative_mtp is None
        else bool(enable_speculative_mtp)
    )
    draft_n_max = MTP_DRAFT_N_MAX if mtp_draft_n_max is None else int(mtp_draft_n_max)
    draft_p_min = MTP_DRAFT_P_MIN if mtp_draft_p_min is None else float(mtp_draft_p_min)

    def report_mtp_status(status: str, message: str | None = None) -> None:
        if mtp_status_callback is None:
            return
        try:
            mtp_status_callback(status, message)
        except Exception as callback_error:
            print(f"WARNING: Could not publish MTP runtime status: {callback_error}")

    if not mtp_enabled:
        report_mtp_status("disabled")
        print("Speculative MTP: disabled for this model load.")
        return load_model_with_diagnostics(model_kwargs, runtime_settings=runtime_settings, analysis_callback=analysis_callback, model_info=model_info)

    try:
        from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
    except (ImportError, AttributeError):
        message = "This llama-cpp-python build does not expose the speculative MTP API."
        report_mtp_status("api_unavailable", message)
        print(
            f"{message} Loading normally without MTP."
        )
        return load_model_with_diagnostics(model_kwargs, runtime_settings=runtime_settings, analysis_callback=analysis_callback, model_info=model_info)

    try:
        speculative_config = SpecConfig(
            spec_type=SpeculativeType.DRAFT_MTP,
            draft_n_max=draft_n_max,
            draft_p_min=draft_p_min,
        )
    except (TypeError, ValueError, AttributeError) as config_error:
        message = (
            "This llama-cpp-python build cannot construct the requested "
            f"SpecConfig: {type(config_error).__name__}: {config_error}"
        )
        report_mtp_status("configuration_unsupported", message)
        print(f"{message} Loading normally without MTP.")
        return load_model_with_diagnostics(model_kwargs, runtime_settings=runtime_settings, analysis_callback=analysis_callback, model_info=model_info)

    mtp_model_kwargs = dict(model_kwargs)
    mtp_model_kwargs["speculative"] = speculative_config

    try:
        model = load_model_with_diagnostics(
            mtp_model_kwargs,
            runtime_settings=runtime_settings,
            quiet_on_error=True,
            analysis_callback=analysis_callback,
            model_info=model_info,
        )
    except Exception as mtp_error:
        failure_message = (
            "Speculative MTP initialization failed. Automatic retry without MTP "
            "was suppressed to prevent loading the main model weights twice. "
            "MTP has been disabled automatically for the next inspection of this "
            "unchanged GGUF in the current app session. You can still re-enable "
            "it manually. "
            f"MTP initialization error: {type(mtp_error).__name__}: {mtp_error}"
        )
        report_mtp_status("initialization_failed", failure_message)
        raise SpeculativeMTPInitializationError(
            failure_message
        ) from mtp_error

    report_mtp_status("initialized")
    print(
        "Speculative MTP: ON "
        f"(draft_n_max={draft_n_max}, draft_p_min={draft_p_min})."
    )
    return model
