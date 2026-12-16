"""Remember GGUF locations selected by the user for the desktop downloader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading

from .storage.paths import APP_DATA_DIR

MODEL_LOCATION_FILE = APP_DATA_DIR / "model_locations.json"
_ALLOWED_ROLES = {"chat", "embedder", "reranker"}
_LOCK = threading.RLock()


def _read_manifest() -> dict[str, str]:
    try:
        payload = json.loads(MODEL_LOCATION_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in payload.items()
        if key in _ALLOWED_ROLES and isinstance(value, str) and value.strip()
    }


def remember_model_location(role: str, model_path: str | os.PathLike[str]) -> None:
    """Persist a user-selected model path without changing model-load settings."""
    if role not in _ALLOWED_ROLES:
        raise ValueError(f"Unsupported model role: {role!r}")
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != ".gguf":
        raise ValueError(f"Selected model is not an existing GGUF file: {path}")

    with _LOCK:
        locations = _read_manifest()
        locations[role] = str(path)
        MODEL_LOCATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = MODEL_LOCATION_FILE.with_name(MODEL_LOCATION_FILE.name + ".tmp")
        temporary.write_text(
            json.dumps(locations, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, MODEL_LOCATION_FILE)


def known_model_locations() -> dict[str, Path]:
    """Return existing user-selected model paths, preferring the latest choices.

    Paths are informational only: the function never changes the paths the
    browser UI uses to load a model.
    """
    with _LOCK:
        manifest = _read_manifest()

    locations: dict[str, Path] = {}
    for role, candidate in manifest.items():
        try:
            path = Path(candidate).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if path.is_file() and path.suffix.casefold() == ".gguf":
            locations[role] = path
    return locations
