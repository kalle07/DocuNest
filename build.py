"""Build the InvenLens onedir distribution and optional Windows installer.

Build the distributable folder:
    python build.py

Build the distributable folder and Inno Setup installer:
    python build.py --installer

For a diagnostic build with a console window:
    python build.py --debug-console

The active environment must already contain the working CUDA-enabled
llama-cpp-python installation. This script never installs or replaces it.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import PyInstaller
    import PyInstaller.__main__
    from PyInstaller.utils.hooks import (
        collect_data_files,
        collect_dynamic_libs,
        collect_submodules,
    )
except ImportError:  # Keep pure build helpers importable for tests and tooling.
    PyInstaller = None  # type: ignore[assignment]
    collect_data_files = None  # type: ignore[assignment]
    collect_dynamic_libs = None  # type: ignore[assignment]
    collect_submodules = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent
ENTRY_POINT = ROOT / "run.py"
APP_NAME = "InvenLens"
DISPLAY_NAME = "InvenLens"
APP_ICON = ROOT / "frontend" / "static" / "icons" / "invenlens.ico"
VERSION_FILE = ROOT / "VERSION"
INSTALLER_SCRIPT = ROOT / "installer" / "InvenLens.iss"

# Uvicorn imports these modules by name when selecting its runtime loop,
# HTTP/WebSocket implementation, and lifespan handler.
EXPLICIT_HIDDEN_IMPORTS = {
    "backend.server",
    "backend.local_import_helper",
    "llama_cpp.llama",
    "llama_cpp.llama_cpp",
    "llama_cpp.llama_chat_format",
    "llama_cpp.llama_speculative",
    "gguf_parser",
    "lancedb",
    "pyarrow",
    "pyarrow.lib",
    "pydantic_core._pydantic_core",
    "multipart.multipart",
    "tkinter",
    "tkinter.filedialog",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan.auto",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
}

# The wxPython PDF-parser desktop window is not part of the FastAPI app.
# The parser's conversion modules are still included through backend imports.
EXCLUDED_MODULES = {
    "backend.pdf_parser.main",
    "wx",
}

# Native libraries and package data that may be loaded from paths rather than
# discovered as ordinary Python imports. PyInstaller handles the other
# dependencies (FastAPI, Pydantic, NumPy, etc.) through normal analysis/hooks.
RESOURCE_PACKAGES = {
    "llama_cpp": {"data": True, "binaries": True},
    "pymupdf": {"data": True, "binaries": True},
    "pyarrow": {"data": True, "binaries": True},
    "lancedb": {"data": False, "binaries": True},
    "gguf_parser": {"data": True, "binaries": False},
}


def package_is_available(package_name: str) -> bool:
    """Return whether an importable package or module is available."""
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def add_hidden_imports(options: list[str]) -> None:
    """Add project and runtime-selected modules without collecting all packages."""
    hidden_imports = set(EXPLICIT_HIDDEN_IMPORTS)

    # The backend has modules imported indirectly by the server and worker
    # processes. Exclude its separate wxPython desktop entry point.
    if package_is_available("backend"):
        try:
            hidden_imports.update(
                collect_submodules(
                    "backend",
                    filter=lambda module_name: module_name not in EXCLUDED_MODULES,
                )
            )
        except Exception as exc:
            raise RuntimeError(f"Could not discover backend modules: {exc}") from exc

    # llama-cpp-python uses runtime-selected modules for chat formats and
    # speculative decoding. Collect only this runtime package's submodules.
    if package_is_available("llama_cpp"):
        try:
            hidden_imports.update(collect_submodules("llama_cpp"))
        except Exception as exc:
            raise RuntimeError(f"Could not discover llama_cpp modules: {exc}") from exc

    for module_name in sorted(hidden_imports):
        if module_name in EXCLUDED_MODULES:
            continue
        if not package_is_available(module_name):
            # Some integrations are optional in the active environment
            # (for example gguf_parser or an optional Uvicorn protocol).
            print(f"Skipping unavailable hidden import: {module_name}")
            continue
        options.append(f"--hidden-import={module_name}")

    for module_name in sorted(EXCLUDED_MODULES):
        options.append(f"--exclude-module={module_name}")


def add_package_resources(options: list[str]) -> None:
    """Collect only required package data and native dynamic libraries."""
    data_exclusions = [
        "**/tests/**",
        "**/test/**",
        "**/testing/**",
        "**/fuzzing/**",
        "**/__pycache__/**",
    ]

    for package_name, settings in RESOURCE_PACKAGES.items():
        if not package_is_available(package_name):
            print(f"Skipping package resources; not installed: {package_name}")
            continue

        if settings["data"]:
            try:
                for source, destination in collect_data_files(
                    package_name,
                    excludes=data_exclusions,
                ):
                    options.append(f"--add-data={source};{destination}")
            except Exception as exc:
                print(f"WARNING: Could not collect {package_name} data files: {exc}")

        if settings["binaries"]:
            try:
                for source, destination in collect_dynamic_libs(package_name):
                    options.append(f"--add-binary={source};{destination}")
            except Exception as exc:
                print(f"WARNING: Could not collect {package_name} native libraries: {exc}")


def parse_args() -> argparse.Namespace:
    """Parse options for the build script itself."""
    parser = argparse.ArgumentParser(
        description="Build the InvenLens Windows onedir distribution and installer."
    )
    parser.add_argument(
        "--debug-console",
        action="store_true",
        help="Build with a console window for diagnosing startup/runtime errors.",
    )
    parser.add_argument(
        "--clean-build",
        action="store_true",
        help="Delete generated build outputs and clear PyInstaller caches; preserve other dist folders.",
    )
    parser.add_argument(
        "--installer",
        action="store_true",
        help="Compile the Inno Setup installer after building the onedir distribution.",
    )
    parser.add_argument(
        "--installer-only",
        action="store_true",
        help="Compile the installer from an existing dist/InvenLens folder.",
    )
    return parser.parse_args()


def configure_parallel_build_environment() -> int:
    """Set parallel-build hints for native build tools invoked by child processes.

    These variables do not parallelize PyInstaller's own analysis or packaging.
    They only affect tools such as GNU Make, CMake, or build extensions that
    explicitly honor the corresponding environment variable.
    """
    raw_jobs = os.environ.get("INVENLENS_BUILD_JOBS", "8")
    try:
        jobs = int(raw_jobs)
    except ValueError as exc:
        raise SystemExit(
            f"INVENLENS_BUILD_JOBS must be a positive integer, got: {raw_jobs!r}"
        ) from exc

    if jobs < 1:
        raise SystemExit("INVENLENS_BUILD_JOBS must be at least 1.")

    # setdefault respects explicit settings supplied by the caller.
    os.environ.setdefault("MAKEFLAGS", f"-j{jobs}")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", str(jobs))
    os.environ.setdefault("MAX_JOBS", str(jobs))
    return jobs


def read_app_version() -> str:
    """Read and validate the four-part-compatible application version."""
    try:
        version = VERSION_FILE.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise SystemExit(f"Could not read {VERSION_FILE}: {exc}") from exc
    parts = version.split(".")
    if not version or len(parts) > 4 or any(not part.isdigit() for part in parts):
        raise SystemExit(f"VERSION must contain 1-4 numeric components, got {version!r}.")
    return version


def write_pyinstaller_version_file(version: str) -> Path:
    """Generate PyInstaller's Python-formatted Windows version resource."""
    parts = tuple(int(part) for part in version.split("."))
    file_version = (parts + (0, 0, 0, 0))[:4]
    target = ROOT / "build" / "version_info.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    content = f"""VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={file_version!r},
    prodvers={file_version!r},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [
          StringStruct('CompanyName', {DISPLAY_NAME!r}),
          StringStruct('FileDescription', '{DISPLAY_NAME} local document workspace'),
          StringStruct('FileVersion', {version!r}),
          StringStruct('InternalName', 'InvenLens'),
          StringStruct('OriginalFilename', 'InvenLens.exe'),
          StringStruct('ProductName', {DISPLAY_NAME!r}),
          StringStruct('ProductVersion', {version!r})
        ]
      )
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    target.write_text(content, encoding="utf-8")
    return target


def find_inno_compiler() -> Path | None:
    """Locate Inno Setup 7, then 6, using PATH or standard install locations."""
    configured_home = os.environ.get("INNO_SETUP_HOME")
    if configured_home:
        home = Path(configured_home).expanduser()
        candidate = home if home.name.casefold() == "iscc.exe" else home / "ISCC.exe"
        if candidate.is_file():
            return candidate

    roots = (
        os.environ.get("ProgramFiles(x86)"),
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramW6432"),
    )
    for version_folder in ("Inno Setup 7", "Inno Setup 6"):
        for root in filter(None, roots):
            candidate = Path(root) / version_folder / "ISCC.exe"
            if candidate.is_file():
                return candidate

    for command in ("ISCC.exe", "ISCC"):
        found = shutil.which(command)
        if found:
            return Path(found)
    return None


def clean_build_outputs() -> None:
    """Remove generated build outputs without deleting user model/data folders.

    Previous portable releases may have been accompanied by ``dist/models``
    or other user-owned folders. A clean build must not erase those files.
    Only known PyInstaller/Inno outputs are removed.
    """
    build_directory = ROOT / "build"
    if build_directory.exists():
        shutil.rmtree(build_directory)

    dist_directory = ROOT / "dist"
    generated_directories = (
        dist_directory / APP_NAME,
        dist_directory / "installer",
        # Remove generated output from the former executable identity so a
        # stale binary cannot be mistaken for the current InvenLens build.
        dist_directory / "ModelChat",
    )
    for directory in generated_directories:
        if directory.exists():
            shutil.rmtree(directory)

    # Remove the old portable one-file binary if present, but deliberately
    # preserve sibling data such as dist/models and dist/knowledge.
    for obsolete_executable in (
        dist_directory / f"{APP_NAME}.exe",
        dist_directory / "ModelChat.exe",
    ):
        if obsolete_executable.is_file():
            obsolete_executable.unlink()

    dist_directory.mkdir(parents=True, exist_ok=True)


def compile_installer(version: str) -> Path:
    """Compile the standard Windows installer using Inno Setup 7 or 6."""
    if not INSTALLER_SCRIPT.is_file():
        raise SystemExit(f"Inno Setup script not found: {INSTALLER_SCRIPT}")
    compiler = find_inno_compiler()
    if compiler is None:
        raise SystemExit(
            "Inno Setup 7 (or 6) compiler (ISCC.exe) was not found. Install Inno Setup 7, "
            "add ISCC.exe to PATH, or set INNO_SETUP_HOME, then run: "
            "python build.py --installer-only"
        )

    output = ROOT / "dist" / "installer"
    output.mkdir(parents=True, exist_ok=True)
    command = [str(compiler), f"/DAppVersion={version}", str(INSTALLER_SCRIPT)]
    print(f"\nCompiling Windows installer with: {compiler}")
    subprocess.run(command, cwd=ROOT, check=True)

    installer = output / f"InvenLens-Setup-{version}.exe"
    if not installer.is_file():
        raise SystemExit(f"Inno Setup completed without producing {installer}")
    print(f"Installer complete: {installer}")
    return installer


def main() -> None:
    args = parse_args()
    build_jobs = configure_parallel_build_environment()
    version = read_app_version()

    if os.name != "nt":
        raise SystemExit("The InvenLens Windows build/installer script must run on Windows.")
    if sys.version_info < (3, 11):
        raise SystemExit("InvenLens packaging requires Python 3.11 or newer.")
    if not args.installer_only:
        if PyInstaller is None:
            raise SystemExit(
                "PyInstaller is missing from this environment. Activate the InvenLens build environment and retry."
            )
        try:
            pyinstaller_major = int(PyInstaller.__version__.split(".", 1)[0])
        except (AttributeError, ValueError):
            pyinstaller_major = 0
        if pyinstaller_major < 6:
            raise SystemExit(
                "InvenLens's onedir layout requires PyInstaller 6 or newer. "
                "Upgrade PyInstaller in the build environment and retry."
            )
    if args.installer and find_inno_compiler() is None:
        raise SystemExit(
            "Inno Setup 7 (or 6) (ISCC.exe) is required for --installer. "
            "Install it, add ISCC.exe to PATH, or set INNO_SETUP_HOME."
        )
    if not args.installer_only and not ENTRY_POINT.is_file():
        raise SystemExit(f"Entry point not found: {ENTRY_POINT}")
    if not args.installer_only and not (ROOT / "frontend").is_dir():
        raise SystemExit(f"Frontend directory not found: {ROOT / 'frontend'}")
    if not args.installer_only and not (ROOT / "backend" / "vram_profiles.json").is_file():
        raise SystemExit(
            f"Default VRAM profile file not found: {ROOT / 'backend' / 'vram_profiles.json'}"
        )

    distribution = ROOT / "dist" / APP_NAME
    executable = distribution / f"{APP_NAME}.exe"

    if args.installer_only:
        if not executable.is_file():
            raise SystemExit(
                f"Existing onedir executable not found: {executable}. Run python build.py first."
            )
        compile_installer(version)
        return

    # Do not install, upgrade, or replace llama-cpp-python. Use the active venv.
    try:
        import llama_cpp  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "llama-cpp-python is missing from this environment. Activate the "
            "environment containing your working CUDA build and retry."
        ) from exc

    # Preserve PyInstaller's work directory by default to keep incremental builds fast.
    if args.clean_build:
        clean_build_outputs()

    version_resource = write_pyinstaller_version_file(version)
    options = [
        str(ENTRY_POINT),
        f"--name={APP_NAME}",
        "--onedir",
        "--contents-directory=_internal",
        "--noconfirm",
        "--log-level=INFO",
        f"--workpath={ROOT / 'build'}",
        f"--distpath={ROOT / 'dist'}",
        f"--specpath={ROOT}",
        f"--paths={ROOT}",
        f"--version-file={version_resource}",
        f"--icon={APP_ICON}",
        # FastAPI serves these files from the packaged _internal/frontend directory.
        f"--add-data={ROOT / 'frontend'};frontend",
        # Initial VRAM profile data is copied into writable user data on first launch.
        f"--add-data={ROOT / 'backend' / 'vram_profiles.json'};backend",
    ]

    if args.clean_build:
        options.append("--clean")

    if args.debug_console:
        options.append("--console")
    else:
        options.append("--windowed")

    add_hidden_imports(options)
    add_package_resources(options)

    print(f"Building {DISPLAY_NAME} ({APP_NAME}.exe) {version} as an onedir distribution")
    print(f"Python: {sys.executable}")
    print(f"PyInstaller: {PyInstaller.__version__}")
    print(f"Native build parallelism hints: {build_jobs} jobs")
    print(f"MAKEFLAGS: {os.environ.get('MAKEFLAGS', '(not set)')}")
    print(
        "PyInstaller cache: cleared for this build."
        if args.clean_build
        else "PyInstaller cache: preserved for incremental builds."
    )
    print("llama-cpp-python: using the active environment; no reinstall is performed.")
    print("Package collection: targeted; collect_all() is not used.")
    if args.clean_build:
        print("Clean build preserves unrelated/user folders under dist; InvenLens never searches them for models.")
    print("Output layout: dist/InvenLens/InvenLens.exe + dist/InvenLens/_internal/.")
    print("Writable models, Knowledge data, settings, logs and temp are stored under APP_DATA_DIR.")
    print("Runtime packaging: onedir (no per-launch PyInstaller _MEI extraction).")
    if args.debug_console:
        print("Output mode: console (diagnostic build).")
    else:
        print("Output mode: windowed (no console).")

    PyInstaller.__main__.run(options)

    if not executable.is_file():
        raise SystemExit(
            "PyInstaller returned without producing the expected onedir executable: "
            f"{executable}"
        )
    print(f"\nBuild complete: {executable}")

    if args.installer:
        compile_installer(version)


if __name__ == "__main__":
    main()
