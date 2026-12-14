"""Start the local FastAPI chat server and open its browser interface."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from typing import TextIO
from urllib.error import URLError
from urllib.request import urlopen

from backend.local_import_helper import helper_state_root, write_import_helper_base_url
from backend.storage.paths import APP_DATA_DIR

import uvicorn


HOST = "127.0.0.1"
PORT = 7777
BROWSER_STARTUP_TIMEOUT_SECONDS = 10.0
RUNTIME_LOG_MAX_BYTES = 5 * 1024 * 1024
_RUNTIME_LOG_STREAM: TextIO | None = None


def configure_windowed_streams() -> None:
    """Provide file-backed stdout/stderr when running without a console.

    PyInstaller's windowed bootloader sets sys.stdout and sys.stderr to None.
    Uvicorn's default formatter calls sys.stderr.isatty(), so a file-backed
    stream is required before uvicorn.run() configures its logging.
    """
    global _RUNTIME_LOG_STREAM

    if sys.stdout is not None and sys.stderr is not None:
        return

    log_directory = APP_DATA_DIR / "logs"
    log_path = log_directory / "modelchat-runtime.log"

    try:
        log_directory.mkdir(parents=True, exist_ok=True)

        # Keep the active log bounded between application launches.
        if log_path.is_file() and log_path.stat().st_size >= RUNTIME_LOG_MAX_BYTES:
            backup_path = log_path.with_name(f"{log_path.name}.1")
            backup_path.unlink(missing_ok=True)
            log_path.replace(backup_path)

        _RUNTIME_LOG_STREAM = log_path.open(
            "a",
            encoding="utf-8",
            buffering=1,
        )
    except OSError:
        # Logging must not prevent the application from starting. Most
        # importantly, stderr must not remain None for Uvicorn's formatter.
        _RUNTIME_LOG_STREAM = open(os.devnull, "w", encoding="utf-8")

    if sys.stdout is None:
        sys.stdout = _RUNTIME_LOG_STREAM
    if sys.stderr is None:
        sys.stderr = _RUNTIME_LOG_STREAM


def open_browser_when_server_is_ready(url: str) -> None:
    """Wait for the HTTP app to respond before opening the browser tab."""
    deadline = time.monotonic() + BROWSER_STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=1.0):
                webbrowser.open(url)
                return
        except (URLError, TimeoutError, OSError):
            time.sleep(0.25)

    print(
        "The browser was not opened automatically because the local server "
        f"did not respond within {BROWSER_STARTUP_TIMEOUT_SECONDS:.0f} seconds."
    )


def main() -> None:
    configure_windowed_streams()

    parser = argparse.ArgumentParser(description="Run the local GGUF browser chat.")
    parser.add_argument("--host", default=HOST, help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=PORT, help=f"Port (default: {PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    helper_url = f"http://127.0.0.1:{args.port}"
    write_import_helper_base_url(helper_state_root(), helper_url)
    print(f"Starting local GGUF chat at {url}")
    print(f"File-manager helper URL: {helper_url}")
    print("Press CTRL+C to stop the server and unload the model.")

    if not args.no_browser:
        threading.Thread(
            target=open_browser_when_server_is_ready,
            args=(url,),
            name="browser-launcher",
            daemon=True,
        ).start()

    uvicorn.run(
        "backend.server:app",
        host=args.host,
        port=args.port,
        reload=False,
        workers=1,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
