"""Canonical per-user InvenLens storage locations.

InvenLens uses a clean application data root. It does not discover, migrate,
read, or fall back to folders belonging to a previous installation identity or
older project copies. A custom root can be explicitly selected with
``INVENLENS_DATA_DIR``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

APP_FOLDER_NAME = "InvenLens"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR_ENV = "INVENLENS_DATA_DIR"


def _default_user_data_root(env: Mapping[str, str], home: Path) -> Path:
    explicit = env.get(DATA_DIR_ENV)
    if explicit and explicit.strip():
        return Path(explicit).expanduser().resolve()
    if env.get("LOCALAPPDATA"):
        return Path(env["LOCALAPPDATA"]) / APP_FOLDER_NAME
    if env.get("APPDATA"):
        return Path(env["APPDATA"]) / APP_FOLDER_NAME
    xdg_root = env.get("XDG_DATA_HOME")
    if xdg_root:
        return Path(xdg_root).expanduser() / APP_FOLDER_NAME
    return home / ".local" / "share" / APP_FOLDER_NAME


def resolve_app_data_dir(
    project_root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Return and create only the canonical InvenLens user-data directory.

    ``project_root`` is retained as an ignored compatibility argument for
    callers/tests; it is never scanned and no project-local data is migrated.
    Previous-product data directories are deliberately not considered.
    """
    del project_root
    environment = os.environ if env is None else env
    user_home = Path.home() if home is None else Path(home)
    target = _default_user_data_root(environment, user_home).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


APP_DATA_DIR = resolve_app_data_dir()
