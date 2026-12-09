#!/usr/bin/env python3
"""Send local PDF/TXT paths to a running ModelChat instance.

This standard-library-only helper is intended for file-manager context menus.
It transfers paths, not file bytes; ModelChat's backend reads and mirrors files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

APP_FOLDER_NAME = "ModelChat"
DEFAULT_URL = "http://127.0.0.1:5000"
MAX_PATHS = 500


def helper_state_root() -> Path:
    """Resolve ModelChat's stable helper settings folder (independent of custom data dir)."""
    if os.environ.get("LOCALAPPDATA"):
        root = Path(os.environ["LOCALAPPDATA"]) / APP_FOLDER_NAME
    elif os.environ.get("APPDATA"):
        root = Path(os.environ["APPDATA"]) / APP_FOLDER_NAME
    elif os.environ.get("XDG_DATA_HOME"):
        root = Path(os.environ["XDG_DATA_HOME"]).expanduser() / APP_FOLDER_NAME
    else:
        root = Path.home() / ".local" / "share" / APP_FOLDER_NAME
    return root / "helper"


def _loopback_url(value: str) -> str:
    """Reject non-loopback URLs so the helper never forwards paths remotely."""
    parsed = urlsplit(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The ModelChat helper URL must use http://127.0.0.1, localhost or ::1.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("The ModelChat helper URL must not contain credentials, query or fragment data.")
    return value.rstrip("/")


def _selected_paths(args: argparse.Namespace) -> list[str]:
    values = list(args.paths or [])
    if args.nautilus_env:
        values.extend(os.environ.get("NAUTILUS_SCRIPT_SELECTED_FILE_PATHS", "").splitlines())
    paths: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Selected file or folder does not exist: {path}")
        if not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unsupported selection: {path}")
        absolute = os.path.abspath(os.fspath(path))
        key = os.path.normcase(absolute)
        if key not in seen:
            paths.append(absolute)
            seen.add(key)
    if not paths:
        raise ValueError("No files or folders were selected.")
    if len(paths) > MAX_PATHS:
        raise ValueError(f"Select at most {MAX_PATHS} files or folders at once.")
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send PDF/TXT files or folders to the local ModelChat import queue."
    )
    parser.add_argument("--url", default=os.environ.get("MODEL_CHAT_URL"), help="Local ModelChat URL (default: saved app URL or port 5000).")
    parser.add_argument("--timeout", type=float, default=3600.0, help="HTTP timeout in seconds (default: 3600).")
    parser.add_argument("--nautilus-env", action="store_true", help="Read selected paths from Nautilus environment variables.")
    parser.add_argument("paths", nargs="*", help="PDF/TXT paths or folders; folder contents are searched recursively.")
    return parser


def send_paths(paths: list[str], base_url: str, token: str, timeout: float) -> dict:
    payload = json.dumps({"paths": paths}).encode("utf-8")
    request = Request(
        f"{base_url}/api/knowledge/import/local-paths",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-ModelChat-Import-Token": token,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            detail = {"detail": str(exc)}
        message = detail.get("detail", detail) if isinstance(detail, dict) else detail
        raise RuntimeError(f"ModelChat rejected the import ({exc.code}): {message}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot reach ModelChat at {base_url}. Start ModelChat first. Details: {exc.reason}"
        ) from exc
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ModelChat returned an invalid response to the import request.") from exc
    if not result.get("accepted"):
        raise RuntimeError(str(result.get("detail") or "ModelChat did not accept the import request."))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        state_root = helper_state_root()
        token_path = state_root / "import.token"
        try:
            token = token_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(
                f"ModelChat helper token is unavailable at {token_path}. Start ModelChat once, then retry."
            ) from exc
        if len(token) < 48:
            raise RuntimeError("The ModelChat helper token is invalid. Restart ModelChat to regenerate it.")

        configured_url_path = state_root / "base_url.txt"
        try:
            configured_url = configured_url_path.read_text(encoding="utf-8").strip()
        except OSError:
            configured_url = DEFAULT_URL
        base_url = _loopback_url(args.url or configured_url or DEFAULT_URL)
        paths = _selected_paths(args)
        print(f"Sending {len(paths)} selected path(s) to ModelChat at {base_url}…", file=sys.stderr)
        result = send_paths(paths, base_url, token, max(1.0, args.timeout))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ModelChat import failed: {exc}", file=sys.stderr)
        return 1

    duplicate_text = " Duplicate SHA-256 decisions are waiting in the ModelChat browser." if result.get("requires_duplicate_decision") else ""
    print(
        f"Accepted {result.get('file_count', len(paths))} PDF/TXT file(s) in import request "
        f"{result.get('request_id')}.{duplicate_text}"
    )
    print("Open or switch to the ModelChat browser tab; the import will appear in the Knowledge Activity log and parser queue.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
