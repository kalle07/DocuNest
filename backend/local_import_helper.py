"""Local file-manager import authentication and inbox persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import tempfile
from datetime import datetime
from typing import Any
import uuid

_HELPER_RELATIVE_PATH = Path("helper")
_TOKEN_FILENAME = "import.token"
_BASE_URL_FILENAME = "base_url.txt"
_INBOX_DIRECTORY = Path(".helper-inbox")
_REQUEST_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def helper_state_root(env=None, home: Path | None = None) -> Path:
    """Return a stable per-user helper settings directory independent of custom data roots."""
    environment = os.environ if env is None else env
    user_home = Path.home() if home is None else Path(home)
    if environment.get("LOCALAPPDATA"):
        root = Path(environment["LOCALAPPDATA"]) / "ModelChat"
    elif environment.get("APPDATA"):
        root = Path(environment["APPDATA"]) / "ModelChat"
    elif environment.get("XDG_DATA_HOME"):
        root = Path(environment["XDG_DATA_HOME"]).expanduser() / "ModelChat"
    else:
        root = user_home / ".local" / "share" / "ModelChat"
    return root / _HELPER_RELATIVE_PATH


def import_helper_token_path(state_root: Path) -> Path:
    """Return the per-user token file path used by the local file-manager helper."""
    return Path(state_root) / _TOKEN_FILENAME


def ensure_import_helper_token(data_root: Path) -> Path:
    """Create a stable random token with owner-only POSIX permissions."""
    token_path = import_helper_token_path(data_root)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    existing = ""
    try:
        existing = token_path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    if len(existing) < 48:
        token = secrets.token_urlsafe(48)
        temporary = token_path.with_name(f".{token_path.name}.{uuid.uuid4().hex}.tmp")
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(token)
            handle.write("\n")
        os.replace(temporary, token_path)
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        # Windows ACLs are inherited from the per-user LocalAppData directory.
        pass
    return token_path


def read_import_helper_token(data_root: Path) -> str:
    """Read the current helper token or return an empty string when uninitialized."""
    path = import_helper_token_path(data_root)
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return token if len(token) >= 48 else ""


def write_import_helper_base_url(data_root: Path, base_url: str) -> Path:
    """Persist the loopback URL used by the helper when the app has a custom port."""
    path = Path(data_root) / _BASE_URL_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(str(base_url).rstrip("/") + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def read_import_helper_base_url(data_root: Path) -> str:
    """Read the configured local server URL, defaulting to port 5000."""
    path = Path(data_root) / _BASE_URL_FILENAME
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return "http://127.0.0.1:5000"
    return value or "http://127.0.0.1:5000"


def helper_inbox_directory(import_root: Path) -> Path:
    """Return the durable inbox used to notify the browser about helper imports."""
    return Path(import_root) / _INBOX_DIRECTORY


def enqueue_helper_import(import_root: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Persist one completed staging result for the browser to process."""
    inbox = helper_inbox_directory(import_root)
    inbox.mkdir(parents=True, exist_ok=True)
    request_id = uuid.uuid4().hex
    record = {
        "request_id": request_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "file_manager",
        "result": result,
    }
    destination = inbox / f"{request_id}.json"
    descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-", suffix=".tmp", dir=inbox)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return record


def list_pending_helper_imports(import_root: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return pending helper imports in creation order, skipping corrupt records."""
    inbox = helper_inbox_directory(import_root)
    if not inbox.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(inbox.glob("[0-9a-f]" * 32 + ".json"), key=lambda item: item.stat().st_mtime):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(record, dict) and record.get("request_id") == path.stem:
            records.append(record)
        if len(records) >= max(1, min(int(limit), 100)):
            break
    return records


def acknowledge_helper_import(import_root: Path, request_id: str) -> bool:
    """Remove a completed or cancelled helper inbox record."""
    if not _REQUEST_ID_RE.fullmatch(str(request_id or "")):
        return False
    inbox = helper_inbox_directory(import_root).resolve()
    target = (inbox / f"{request_id}.json").resolve()
    try:
        target.relative_to(inbox)
    except ValueError:
        return False
    try:
        target.unlink()
    except FileNotFoundError:
        return False
    return True


def valid_helper_request_id(value: str) -> bool:
    """Validate the opaque identifier received from the browser acknowledgement."""
    return bool(_REQUEST_ID_RE.fullmatch(str(value or "")))
