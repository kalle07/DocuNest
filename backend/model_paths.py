r"""Conventional GGUF locations in the persistent per-user ModelChat data folder.

New installations keep models under ``%LOCALAPPDATA%\ModelChat\models`` so
application upgrades and uninstalls never remove downloaded model files. The
old executable-adjacent folders remain searchable as legacy locations.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TypeAlias

from .storage.paths import APP_DATA_DIR

PathLike: TypeAlias = str | Path


def _resolve_application_root(
    *,
    frozen: bool | None = None,
    executable: PathLike | None = None,
    source_file: PathLike | None = None,
) -> Path:
    """Return the executable directory when frozen, otherwise the project root.

    This is retained for legacy-model discovery and source-mode diagnostics; it
    is no longer the default storage location for models or writable data.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if is_frozen:
        exe_path = Path(executable if executable is not None else sys.executable)
        return exe_path.expanduser().resolve().parent

    module_path = Path(source_file if source_file is not None else __file__)
    return module_path.expanduser().resolve().parents[1]


def _resolve_model_directories(data_root: Path) -> tuple[Path, Path, Path]:
    """Return the persistent models root and its chat/Knowledge subfolders."""
    models_root = Path(data_root).expanduser().resolve() / "models"
    return models_root, models_root / "llm", models_root / "embedder"


# The EXE/project root is used only to discover old portable model folders.
APP_ROOT = _resolve_application_root()
PROJECT_ROOT = APP_ROOT  # Backward-compatible public alias.
LEGACY_MODELS_ROOT = APP_ROOT / "models"
MODELS_ROOT, LLM_MODELS_DIR, KNOWLEDGE_MODELS_DIR = _resolve_model_directories(APP_DATA_DIR)



def find_model_file(directory: PathLike, filename: str) -> Path | None:
    """Find one GGUF by filename only, tolerating case differences on disk.

    The default model locations are authoritative for built-in models. This
    helper deliberately does not inspect file contents or calculate hashes.
    """
    folder = Path(directory).expanduser()
    candidate = folder / filename
    try:
        if candidate.is_file():
            return candidate.resolve()
        if not folder.is_dir():
            return None
        wanted = filename.casefold()
        for item in folder.iterdir():
            if item.is_file() and item.name.casefold() == wanted:
                return item.resolve()
    except OSError:
        return None
    return None

def ensure_model_directory(directory: Path) -> Path:
    """Create and return a writable model folder for a native file picker.

    If the configured data directory is unavailable, fall back to the user's
    home directory rather than attempting to write under the installed program
    directory, which is commonly read-only.
    """
    target = Path(directory).expanduser()
    try:
        target.mkdir(parents=True, exist_ok=True)
        if target.is_dir():
            return target
    except OSError:
        pass

    fallback = APP_DATA_DIR
    try:
        fallback.mkdir(parents=True, exist_ok=True)
        if fallback.is_dir():
            return fallback
    except OSError:
        pass
    return Path.home()
