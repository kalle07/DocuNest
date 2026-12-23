"""Track runtime MTP initialization results for inspected GGUF files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, MutableMapping


def mtp_model_identity(model_path: str | os.PathLike[str]) -> str:
    """Return a path + filesystem-fingerprint key for one GGUF revision."""
    path = Path(model_path).expanduser().resolve(strict=True)
    stat = path.stat()
    return json.dumps(
        [os.path.normcase(str(path)), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns],
        separators=(",", ":"),
    )


def record_mtp_runtime_result(
    history: MutableMapping[str, dict[str, Any]],
    model_path: str | os.PathLike[str],
    *,
    status: str,
    message: str | None = None,
) -> None:
    """Remember whether native MTP initialization succeeded for this GGUF."""
    if status not in {
        "initialized", "initialization_failed", "api_unavailable",
        "configuration_unsupported",
    }:
        raise ValueError(f"Unsupported MTP runtime status: {status!r}")
    identity = mtp_model_identity(model_path)
    history[identity] = {"status": status, "message": message}
    # Bound memory use if many unrelated GGUF files are tested in one session.
    while len(history) > 100:
        history.pop(next(iter(history)))


def apply_mtp_runtime_result(
    model_info: dict[str, Any],
    history: MutableMapping[str, dict[str, Any]],
    model_path: str | os.PathLike[str],
) -> dict[str, Any] | None:
    """Apply a previous native MTP result to fresh GGUF inspection data.

    A failure disables automatic MTP for the same unchanged file during this
    app session. Metadata detection is preserved: it still describes the GGUF,
    not compatibility with the current llama.cpp runtime.
    """
    try:
        result = history.get(mtp_model_identity(model_path))
    except (OSError, RuntimeError, ValueError):
        return None
    if not isinstance(result, dict):
        return None

    model_info["mtp_runtime_status"] = result.get("status")
    model_info["mtp_runtime_message"] = result.get("message")
    if result.get("status") != "initialized":
        defaults = model_info.get("defaults")
        if isinstance(defaults, dict):
            defaults["enable_speculative_mtp"] = False
            defaults["mtp_draft_n_max"] = 0
    return result
