"""Canonical GGUF locations in the persistent per-user InvenLens data folder."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from .storage.paths import APP_DATA_DIR

PathLike: TypeAlias = str | Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_model_directories(data_root: Path) -> tuple[Path, Path, Path]:
    """Return the persistent models root and its chat/Knowledge subfolders."""
    models_root = Path(data_root).expanduser().resolve() / "models"
    return models_root, models_root / "llm", models_root / "embedder"


MODELS_ROOT, LLM_MODELS_DIR, KNOWLEDGE_MODELS_DIR = _resolve_model_directories(APP_DATA_DIR)


def find_model_file(directory: PathLike, filename: str) -> Path | None:
    """Find one GGUF in the specified canonical or explicitly selected folder."""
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
    """Create and return the canonical InvenLens model folder."""
    target = Path(directory).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    return target
