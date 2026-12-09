"""Conventional on-disk locations for local GGUF model files."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = PROJECT_ROOT / "models"
LLM_MODELS_DIR = MODELS_ROOT / "llm"
KNOWLEDGE_MODELS_DIR = MODELS_ROOT / "embedder"


def ensure_model_directory(directory: Path) -> Path:
    """Create and return a model directory, falling back to the project root."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_dir():
            return directory
    except OSError:
        pass
    return PROJECT_ROOT
