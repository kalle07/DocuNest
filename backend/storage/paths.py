"""Stable per-user data locations for movable/copyable application folders.

Application data must not live beside the source code: users commonly copy or
replace the project directory while keeping the same document libraries.
Legacy ``<project>/data`` stores are copied to the stable user-data directory
on first startup when that directory does not yet contain user content.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sqlite3
from typing import Mapping

APP_FOLDER_NAME = "ModelChat"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_user_data_root(env: Mapping[str, str], home: Path) -> Path:
    explicit = env.get("MODEL_CHAT_DATA_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()

    if env.get("LOCALAPPDATA"):
        return Path(env["LOCALAPPDATA"]) / APP_FOLDER_NAME
    if env.get("APPDATA"):
        return Path(env["APPDATA"]) / APP_FOLDER_NAME

    xdg_root = env.get("XDG_DATA_HOME")
    if xdg_root:
        return Path(xdg_root).expanduser() / APP_FOLDER_NAME
    return home / ".local" / "share" / APP_FOLDER_NAME


def _metadata_score(data_root: Path) -> int:
    """Estimate whether a data directory contains user-created library data."""
    score = 0
    metadata_db = data_root / "knowledge" / "metadata.sqlite"
    if metadata_db.is_file():
        try:
            connection = sqlite3.connect(f"{metadata_db.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
            try:
                tables = {
                    row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "libraries" in tables:
                    score += 100 * int(connection.execute(
                        "SELECT COUNT(*) FROM libraries WHERE id <> 'default'"
                    ).fetchone()[0])
                    # The built-in library can also contain user-created data
                    # or may have been renamed without changing its stable ID.
                    columns = {
                        row[1] for row in connection.execute("PRAGMA table_info(libraries)").fetchall()
                    }
                    if "name" in columns:
                        score += 100 * int(connection.execute(
                            "SELECT COUNT(*) FROM libraries "
                            "WHERE id='default' AND name <> 'Default Library'"
                        ).fetchone()[0])
                if "documents" in tables:
                    score += 20 * int(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                if "topics" in tables:
                    score += 10 * int(connection.execute("SELECT COUNT(*) FROM topics").fetchone()[0])
                if "library_documents" in tables:
                    score += 5 * int(connection.execute("SELECT COUNT(*) FROM library_documents").fetchone()[0])
                if "chat_knowledge_config" in tables:
                    score += 2 * int(connection.execute(
                        "SELECT COUNT(*) FROM chat_knowledge_config"
                    ).fetchone()[0])
            finally:
                connection.close()
        except (OSError, sqlite3.Error):
            # A damaged DB is still valuable and must never be treated as empty.
            score += 1

    library_index = data_root / "chat_library" / "library.json"
    if library_index.is_file():
        try:
            payload = json.loads(library_index.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                score += 10 * len(payload.get("folders", []))
                score += 10 * len(payload.get("chats", []))
        except (OSError, json.JSONDecodeError):
            score += 1
    conversations = data_root / "chat_library" / "conversations"
    if conversations.is_dir():
        score += len(list(conversations.glob("*.json")))

    # LanceDB can be the only remaining data artefact after a partial metadata
    # migration. Count its non-empty files as recoverable user data.
    vector_dir = data_root / "knowledge" / "vectors.lancedb"
    if vector_dir.is_dir():
        try:
            score += sum(1 for path in vector_dir.rglob("*") if path.is_file() and path.stat().st_size > 0)
        except OSError:
            score += 1
    return score


def _candidate_data_roots(project_root: Path, home: Path, env: Mapping[str, str]) -> list[Path]:
    candidates: list[Path] = []
    explicit_legacy = env.get("MODEL_CHAT_LEGACY_DATA_DIR")
    if explicit_legacy:
        candidates.append(Path(explicit_legacy).expanduser())

    candidates.extend((project_root / "data", Path.cwd() / "data"))

    # The earlier builds were commonly kept under Documents/python. Search
    # only direct project children and only known chat-project folder names.
    python_root = home / "Documents" / "python"
    if python_root.is_dir():
        try:
            for child in python_root.iterdir():
                if not child.is_dir():
                    continue
                lowered = child.name.casefold()
                legacy_data = child / "data"
                has_modelchat_data = (
                    (legacy_data / "knowledge" / "metadata.sqlite").is_file()
                    or (legacy_data / "chat_library" / "library.json").is_file()
                )
                if (lowered.startswith("model_chat")
                        or lowered in {"summarizer", "local_gguf_chat"}
                        or has_modelchat_data):
                    candidates.append(legacy_data)
        except OSError:
            pass

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate.absolute()
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            unique.append(resolved)
    return unique



def _backup_sqlite_database(source: Path, destination: Path) -> None:
    """Use SQLite's backup API so committed WAL transactions are migrated."""
    if not source.is_file():
        return
    source_connection = sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0
    )
    destination_connection = sqlite3.connect(destination, timeout=10.0)
    try:
        source_connection.backup(destination_connection)
        destination_connection.commit()
    finally:
        destination_connection.close()
        source_connection.close()


def resolve_app_data_dir(
    project_root: Path = PROJECT_ROOT,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Return the stable per-user data root, migrating a populated legacy store.

    ``MODEL_CHAT_DATA_DIR`` can explicitly override the storage root. Existing
    stable data always wins. A legacy data folder is migrated only if the
    stable location has no meaningful user-created data, preventing accidental
    replacement of a populated new database.
    """
    environment = os.environ if env is None else env
    user_home = Path.home() if home is None else Path(home)
    target = _default_user_data_root(environment, user_home).expanduser().resolve()

    if environment.get("MODEL_CHAT_DATA_DIR"):
        target.mkdir(parents=True, exist_ok=True)
        return target

    target_score = _metadata_score(target)
    if target_score == 0:
        legacy_candidates = []
        for candidate in _candidate_data_roots(Path(project_root).resolve(), user_home, environment):
            if candidate == target or not candidate.is_dir():
                continue
            score = _metadata_score(candidate)
            if score > 0:
                try:
                    modified = max((p.stat().st_mtime for p in candidate.rglob("*") if p.is_file()), default=0)
                except OSError:
                    modified = 0
                legacy_candidates.append((score, modified, candidate))

        if legacy_candidates:
            # Prefer the directory with the most recoverable user content; use
            # recency only to break ties between older project copies.
            legacy_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _score, _modified, source = legacy_candidates[0]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = target.with_name(f"{target.name}.empty-backup")
                if backup.exists():
                    shutil.rmtree(backup)
                os.replace(target, backup)
            shutil.copytree(source, target)
            # Replace the raw copied SQLite file with a transactionally
            # consistent backup that includes committed WAL contents.
            source_db = source / "knowledge" / "metadata.sqlite"
            target_db = target / "knowledge" / "metadata.sqlite"
            if source_db.is_file():
                target_db.parent.mkdir(parents=True, exist_ok=True)
                _backup_sqlite_database(source_db, target_db)
                for suffix in ("-wal", "-shm"):
                    Path(f"{target_db}{suffix}").unlink(missing_ok=True)
            marker = target / "migration.json"
            marker.write_text(json.dumps({
                "migrated_from": str(source),
                "migrated_at": __import__("datetime").datetime.now().astimezone().isoformat(),
            }, indent=2), encoding="utf-8")
            print(f"Migrated existing ModelChat data from: {source}")

    target.mkdir(parents=True, exist_ok=True)
    return target


APP_DATA_DIR = resolve_app_data_dir()
