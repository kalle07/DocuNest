"""Remember GGUF locations selected by the user for the desktop downloader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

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


def _decode_setting(value: str | None) -> str | None:
    if not value:
        return None
    try:
        decoded: Any = json.loads(value)
    except json.JSONDecodeError:
        decoded = value
    return decoded if isinstance(decoded, str) and decoded.strip() else None


def _legacy_database_locations() -> dict[str, list[str]]:
    """Read paths persisted by previous ModelChat builds, if the DB exists."""
    database_path = APP_DATA_DIR / "knowledge" / "metadata.sqlite"
    if not database_path.is_file():
        return {}

    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=2.0)
        connection.row_factory = sqlite3.Row
    except sqlite3.Error:
        return {}

    result: dict[str, list[str]] = {role: [] for role in _ALLOWED_ROLES}
    try:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "model_settings" in tables:
            settings = {
                str(row["key"]): str(row["value"])
                for row in connection.execute("SELECT key,value FROM model_settings")
            }
            for role, setting_key in (
                ("chat", "chat_model_path"),
                ("embedder", "embedder_path"),
                ("reranker", "reranker_path"),
            ):
                decoded = _decode_setting(settings.get(setting_key))
                if decoded:
                    result[role].append(decoded)

        if "embedders" in tables:
            columns = {
                str(row[1]) for row in connection.execute("PRAGMA table_info(embedders)")
            }
            if "model_path" in columns:
                order_column = "updated_at" if "updated_at" in columns else "rowid"
                rows = connection.execute(
                    f"SELECT model_path FROM embedders ORDER BY {order_column} DESC"
                ).fetchall()
                result["embedder"].extend(
                    str(row["model_path"]) for row in rows if row["model_path"]
                )
    except sqlite3.Error:
        # A busy or old database must not prevent the desktop control window.
        pass
    finally:
        connection.close()
    return result


def known_model_locations() -> dict[str, Path]:
    """Return existing user-selected model paths, preferring the latest choices.

    Paths are informational only: the function never changes the paths the
    browser UI uses to load a model.
    """
    with _LOCK:
        manifest = _read_manifest()

    legacy = _legacy_database_locations()
    locations: dict[str, Path] = {}
    for role in ("chat", "embedder", "reranker"):
        candidates = []
        if manifest.get(role):
            candidates.append(manifest[role])
        candidates.extend(legacy.get(role, []))
        for candidate in candidates:
            try:
                path = Path(candidate).expanduser().resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if path.is_file() and path.suffix.casefold() == ".gguf":
                locations[role] = path
                break
    return locations
