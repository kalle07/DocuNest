"""Source upload, import, scanning and browsing endpoints."""

from __future__ import annotations

from typing import Any
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import re
import shutil
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from ..api_models.knowledge import (
    KnowledgeImportRenameRequest, KnowledgeImportRequest,
    KnowledgeImportResolveRequest, KnowledgeIngestionDuplicateResolveRequest,
    KnowledgeLocalImportRequest, KnowledgeHelperImportAckRequest, KnowledgeScanRequest,
)
from ..knowledge_common import KNOWLEDGE_ROOT, _stable_document_id
from ..local_import_helper import (
    acknowledge_helper_import, enqueue_helper_import, helper_state_root,
    list_pending_helper_imports, read_import_helper_token,
)
from ..model_paths import KNOWLEDGE_MODELS_DIR, ensure_model_directory
from .common import _knowledge_service

router = APIRouter()

def _native_knowledge_dialog(kind: str) -> Any:
    """Open a native Windows file/folder picker for the local server process."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise RuntimeError(f"Native file dialogs are unavailable: {exc}") from exc
    root = tk.Tk()
    root.withdraw()
    try:
        # Give every native picker an explicit Tk owner. The model picker already
        # did this; PDF and folder pickers must do the same so Windows restores
        # focus to the correct application after the Explorer dialog closes.
        root.attributes("-topmost", True)
        root.update_idletasks()

        if kind == "embedder" or kind == "reranker":
            value = filedialog.askopenfilename(
                parent=root,
                title="Select GGUF model",
                initialdir=str(ensure_model_directory(KNOWLEDGE_MODELS_DIR)),
                filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
            )
            return value or None
        if kind == "folder":
            value = filedialog.askdirectory(
                parent=root,
                title="Select a folder containing PDF/TXT files",
            )
            return [value] if value else []
        values = filedialog.askopenfilenames(
            parent=root,
            title="Select PDF or TXT documents",
            filetypes=[("PDF and text files", "*.pdf *.txt"), ("PDF files", "*.pdf"),
                       ("Text files", "*.txt"), ("All files", "*.*")],
        )
        return list(values)
    finally:
        root.destroy()


@router.get("/api/knowledge/status")
def knowledge_status(request: Request) -> dict[str, Any]:
    service = _knowledge_service(request.app)
    with service.store._connection() as connection:
        documents = connection.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
        indexed = connection.execute(
            "SELECT COUNT(*) AS n FROM documents WHERE active_index_version IS NOT NULL AND index_status='ready'"
        ).fetchone()["n"]
        chunks = connection.execute(
            "SELECT COALESCE(SUM(chunk_count),0) AS n FROM documents WHERE active_index_version IS NOT NULL AND index_status='ready'"
        ).fetchone()["n"]
    return {
        **service.model_status(),
        "libraries": service.store.list_libraries(),
        "document_count": int(documents),
        "indexed_document_count": int(indexed),
        "chunk_count": int(chunks),
        "storage_path": str(service.store.path.parent),
    }


def _safe_import_filename(filename: str) -> str:
    """Keep the original base filename while removing invalid filesystem characters."""
    supplied_name = str(filename or "").replace("\\", "/").split("/")[-1].strip()
    suffix = Path(supplied_name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {supplied_name or 'unnamed file'}. Only PDF and TXT are supported.",
        )
    stem = Path(supplied_name).stem
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
    safe_stem = (safe_stem or "document")[:180]
    return f"{safe_stem}{suffix}"


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _existing_import_name(import_root: Path, filename: str) -> Path | None:
    """Resolve an older flat import name case-insensitively (compatibility helper)."""
    target_key = filename.casefold()
    try:
        return next((item for item in import_root.iterdir()
                     if item.is_file() and item.name.casefold() == target_key), None)
    except FileNotFoundError:
        return None


def _commit_import_copy(
    temporary_path: Path, filename: str, import_root: Path, *, overwrite_existing: bool = False,
) -> tuple[Path, bool]:
    """Legacy flat-file helper retained for existing integrations."""
    import_root.mkdir(parents=True, exist_ok=True)
    destination = _existing_import_name(import_root, filename)
    incoming_hash = _hash_file(temporary_path)
    if destination is not None:
        if _hash_file(destination) == incoming_hash:
            temporary_path.unlink(missing_ok=True)
            return destination.resolve(), False
        if not overwrite_existing:
            raise HTTPException(status_code=409, detail=f"A different file named '{filename}' already exists.")
    else:
        destination = import_root / filename
    os.replace(temporary_path, destination)
    return destination.resolve(), False


def _safe_mirror_component(value: str, *, preserve_extension: bool = False) -> str:
    """Sanitize one mirrored path component and preserve supported file suffixes."""
    component = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value or "")).strip(" .")
    if component in {"", ".", ".."}:
        return "_"
    if preserve_extension:
        suffix = Path(component).suffix.lower()
        if suffix in {".pdf", ".txt"}:
            stem = component[:-len(suffix)]
            return f"{stem[:120 - len(suffix)]}{suffix}"
    return component[:120]


def _mirror_relative_path(original_path: str | None, relative_path: str, filename: str) -> Path:
    """Mirror the source directory hierarchy below Knowledge/imports/mirror."""
    if original_path:
        raw_path = str(original_path)
        if re.match(r"^[A-Za-z]:[\\/]", raw_path) or raw_path.startswith("\\\\"):
            windows_path = PureWindowsPath(raw_path)
            if windows_path.drive.startswith("\\\\"):
                # UNC drive contains server/share; parts[1:-1] contains only
                # directories between the share root and the filename.
                unc_root = [part for part in windows_path.drive.lstrip("\\").split("\\") if part]
                prefix = ["windows", "UNC", *unc_root, *windows_path.parts[1:-1]]
            else:
                prefix = ["windows", windows_path.drive.rstrip(":")]
                prefix.extend(windows_path.parts[1:-1])
            parts = prefix + [filename]
        else:
            posix_path = Path(raw_path).expanduser().resolve()
            parts = ["posix", *posix_path.parts[1:-1], filename]
    else:
        supplied = PurePosixPath(str(relative_path or filename).replace("\\", "/"))
        directories = [part for part in supplied.parts[:-1] if part not in {"", ".", "..", "/"}]
        parts = ["drop", *directories, filename]
    cleaned_directories = [
        _safe_mirror_component(part) for part in parts[:-1]
        if part not in {"", ".", "..", "/", "\\"}
    ]
    cleaned_name = _safe_mirror_component(parts[-1] if parts else filename, preserve_extension=True)
    cleaned = [*cleaned_directories, cleaned_name]
    return Path("mirror", *cleaned)


def _collect_import_sources(paths: list[str]) -> list[Path]:
    """Expand Explorer file/folder selections to PDF/TXT files."""
    found: dict[str, Path] = {}
    for raw_path in paths:
        source = Path(raw_path).expanduser().resolve()
        if source.is_dir():
            for candidate in source.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in {".pdf", ".txt"}:
                    resolved = candidate.resolve()
                    found[str(resolved).casefold()] = resolved
        elif source.is_file() and source.suffix.lower() in {".pdf", ".txt"}:
            found[str(source).casefold()] = source
        elif source.exists():
            raise HTTPException(status_code=400, detail=f"Unsupported source: {source}")
        else:
            raise HTTPException(status_code=404, detail=f"Selected file or folder does not exist: {source}")
    if len(found) > 500:
        raise HTTPException(status_code=400, detail="A maximum of 500 PDF/TXT files can be imported at once.")
    return sorted(found.values(), key=lambda item: (item.name.casefold(), str(item).casefold()))


def _copy_local_sources_to_imports(paths: list[str]) -> dict[str, Any]:
    """Compatibility facade for callers which import local files directly."""
    from ..knowledge_store import KnowledgeStore

    sources = _collect_import_sources(paths)
    store = KnowledgeStore(KNOWLEDGE_ROOT / "metadata.sqlite")
    return _stage_batch(
        KNOWLEDGE_ROOT / "imports", store,
        [{"source_path": source, "original_path": str(source), "relative_path": str(source), "name": source.name}
         for source in sources],
    )


def _index_legacy_imports(store: Any, import_root: Path) -> None:
    """Backfill hashes only for source files still referenced by a library.

    Scanning every file under imports would resurrect duplicate identities for
    documents whose library references were cleared or deleted. The mirrored
    source bytes are retained on disk, but are no longer considered an active
    duplicate until the user imports them again.
    """
    known = {str(Path(item["path"]).resolve()).casefold(): item for item in store.list_imported_sources()}
    try:
        referenced_paths = store.list_referenced_import_source_paths()
    except AttributeError:
        # Compatibility with lightweight test doubles and older store adapters.
        referenced_paths = set()
    for raw_path in sorted(referenced_paths, key=str.casefold):
        resolved = Path(raw_path).expanduser().resolve()
        try:
            resolved.relative_to(import_root.resolve())
        except ValueError:
            continue
        if not resolved.is_file() or resolved.suffix.lower() not in {".pdf", ".txt"}:
            continue
        try:
            stat = resolved.stat()
            previous = known.get(str(resolved).casefold())
            if previous and int(previous.get("file_size") or -1) == stat.st_size \
                    and int(previous.get("modified_ns") or -1) == stat.st_mtime_ns:
                continue
            store.upsert_imported_source(
                str(resolved), _hash_file(resolved), resolved.suffix.lower().lstrip("."),
                stat.st_size, stat.st_mtime_ns,
                str(previous.get("original_path")) if previous and previous.get("original_path") else None,
            )
        except OSError:
            # A source may disappear while an import folder is being indexed.
            continue


def _duplicate_groups(items: list[dict[str, Any]], store: Any) -> list[dict[str, Any]]:
    """Build duplicate choices for repeated SHA values in storage or this batch."""
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_sha.setdefault(str(item["sha256"]), []).append(item)
    groups: list[dict[str, Any]] = []
    for sha256, incoming in by_sha.items():
        existing = [
            row for row in store.get_imported_sources_by_sha(sha256)
            if Path(str(row.get("path") or "")).is_file()
        ]
        if not existing and len(incoming) < 2:
            continue
        groups.append({
            "sha256": sha256,
            "incoming": [{
                "id": item["id"], "name": item["name"],
                "relative_path": item["relative_path"], "source_type": item["source_type"],
            } for item in incoming],
            "existing": [{
                "path": row["path"], "name": Path(str(row["path"])).name,
                "original_path": row.get("original_path"),
            } for row in existing],
        })
    return groups


def _stage_batch(
    import_root: Path, store: Any, sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stage files, calculate SHA-256 for each, and return duplicate decisions if needed."""
    if not sources:
        raise HTTPException(status_code=400, detail="No PDF or TXT files were found in the selection.")
    if len(sources) > 500:
        raise HTTPException(status_code=400, detail="A maximum of 500 PDF/TXT files can be imported at once.")
    import_root.mkdir(parents=True, exist_ok=True)
    _index_legacy_imports(store, import_root)
    batch_id = uuid.uuid4().hex
    stage_dir = import_root / ".staging" / batch_id
    stage_dir.mkdir(parents=True, exist_ok=False)
    staged_items: list[dict[str, Any]] = []
    try:
        for number, source in enumerate(sources):
            filename = _safe_import_filename(str(source["name"]))
            staged_path = stage_dir / f"{number:04d}.stage"
            if source.get("source_path"):
                shutil.copy2(Path(source["source_path"]), staged_path)
            else:
                with staged_path.open("xb") as output:
                    while chunk := source["stream"].read(1024 * 1024):
                        output.write(chunk)
            stat = staged_path.stat()
            if stat.st_size <= 0:
                raise HTTPException(status_code=400, detail=f"Empty file: {filename}")
            digest = _hash_file(staged_path)
            staged_items.append({
                "id": f"{number:04d}", "staged_name": staged_path.name,
                "name": filename, "original_path": str(source.get("original_path") or "") or None,
                "relative_path": str(source.get("relative_path") or filename),
                "source_type": Path(filename).suffix.lower().lstrip("."),
                "sha256": digest, "file_size": stat.st_size,
            })
        duplicates = _duplicate_groups(staged_items, store)
        manifest = {"batch_id": batch_id, "items": staged_items, "duplicates": duplicates}
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        if duplicates:
            return {
                "requires_duplicate_decision": True, "batch_id": batch_id,
                "duplicates": duplicates, "total_files": len(staged_items),
            }
        return _commit_staged_batch(batch_id, import_root, store, choices={})
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            stage_dir.parent.rmdir()
        except OSError:
            pass
        raise


def _unique_copy_destination(import_root: Path, batch_id: str, item: dict[str, Any]) -> Path:
    """Choose a unique mirrored path for a deliberate physical duplicate."""
    relative = _mirror_relative_path(
        item.get("original_path"), item.get("relative_path") or item["name"], item["name"]
    )
    return import_root / "copies" / batch_id / item["id"] / relative


def _commit_staged_batch(
    batch_id: str, import_root: Path, store: Any, choices: dict[str, str],
) -> dict[str, Any]:
    """Commit staged sources using the per-SHA overwrite/copy decisions."""
    stage_dir = (import_root / ".staging" / batch_id).resolve()
    try:
        stage_dir.relative_to((import_root / ".staging").resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid import batch identifier.") from exc
    manifest_path = stage_dir / "manifest.json"
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail="The staged import batch expired or was already committed.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = list(manifest.get("items") or [])
    duplicate_groups = list(manifest.get("duplicates") or [])
    duplicate_sha = {str(group["sha256"]) for group in duplicate_groups}
    for sha256 in duplicate_sha:
        if choices.get(sha256) not in {"overwrite", "copy"}:
            raise HTTPException(status_code=422, detail=f"Choose overwrite or copy for SHA-256 {sha256}.")
    if set(choices) - duplicate_sha:
        raise HTTPException(status_code=422, detail="An import decision refers to an unknown SHA-256 group.")

    import_root.mkdir(parents=True, exist_ok=True)
    paths_by_id: dict[str, str] = {}
    created = 0
    reused = 0
    source_hashes: list[dict[str, str]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        grouped.setdefault(str(item["sha256"]), []).append(item)

    try:
        for sha256, group_items in grouped.items():
            policy = choices.get(sha256, "copy")
            existing = [
                row for row in store.get_imported_sources_by_sha(sha256)
                if Path(str(row.get("path") or "")).is_file()
            ]
            if policy == "overwrite" and existing:
                preferred = next((
                    row for row in existing
                    if row.get("original_path") and any(
                        str(row.get("original_path")).casefold() == str(item.get("original_path") or "").casefold()
                        for item in group_items
                    )
                ), existing[0])
                canonical = str(Path(preferred["path"]).resolve())
                for item in group_items:
                    paths_by_id[item["id"]] = canonical
                    reused += 1
                    source_hashes.append({"path": canonical, "sha256": sha256})
                continue

            for position, item in enumerate(group_items):
                staged_path = stage_dir / item["staged_name"]
                if not staged_path.is_file():
                    raise HTTPException(status_code=410, detail=f"Staged file is missing: {item['name']}")
                if policy == "overwrite" and position > 0:
                    canonical = paths_by_id[group_items[0]["id"]]
                    paths_by_id[item["id"]] = canonical
                    reused += 1
                    source_hashes.append({"path": canonical, "sha256": sha256})
                    continue

                relative = _mirror_relative_path(
                    item.get("original_path"), item.get("relative_path") or item["name"], item["name"]
                )
                destination = import_root / relative
                if policy == "copy" and (sha256 in duplicate_sha):
                    destination = _unique_copy_destination(import_root, batch_id, item)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    try:
                        if _hash_file(destination) == sha256:
                            staged_path.unlink(missing_ok=True)
                            reused += 1
                            paths_by_id[item["id"]] = str(destination.resolve())
                            stat = destination.stat()
                            store.upsert_imported_source(
                                str(destination), sha256, item["source_type"], stat.st_size, stat.st_mtime_ns,
                                item.get("original_path"),
                            )
                            source_hashes.append({"path": str(destination.resolve()), "sha256": sha256})
                            continue
                    except OSError:
                        pass
                    # A dropped file has no trustworthy absolute source path.
                    # Different bytes with the same basename therefore need a
                    # distinct mirrored location rather than replacing an import.
                    if not item.get("original_path"):
                        destination = (
                            import_root / "mirror" / "drop-collisions" / batch_id
                            / item["id"] / item["name"]
                        )
                        destination.parent.mkdir(parents=True, exist_ok=True)
                temporary_destination = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.incoming")
                shutil.copy2(staged_path, temporary_destination)
                os.replace(temporary_destination, destination)
                stat = destination.stat()
                store.upsert_imported_source(
                    str(destination), sha256, item["source_type"], stat.st_size, stat.st_mtime_ns,
                    item.get("original_path"),
                )
                paths_by_id[item["id"]] = str(destination.resolve())
                created += 1
                source_hashes.append({"path": str(destination.resolve()), "sha256": sha256})
        ordered_paths = list(dict.fromkeys(paths_by_id[item["id"]] for item in items))
        return {
            "paths": ordered_paths, "uploaded": created, "reused": reused,
            "source_hashes": source_hashes, "storage_path": str(import_root),
            "requires_duplicate_decision": False,
        }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            stage_dir.parent.rmdir()
        except OSError:
            # Another import may still have an active staging directory.
            pass


def _cancel_staged_batch(batch_id: str, import_root: Path) -> bool:
    """Discard temporary upload bytes when the user cancels the duplicate prompt."""
    stage_dir = (import_root / ".staging" / str(batch_id)).resolve()
    try:
        stage_dir.relative_to((import_root / ".staging").resolve())
    except ValueError:
        return False
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            stage_dir.parent.rmdir()
        except OSError:
            pass
        return True
    return False


def _path_is_within(path: Path, root: Path) -> bool:
    """Return whether a resolved path is contained by a resolved root."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@router.post("/api/knowledge/ingest/resolve-duplicates")
def knowledge_resolve_ingestion_duplicates(
    body: KnowledgeIngestionDuplicateResolveRequest, request: Request,
) -> dict[str, Any]:
    """Create a distinct managed copy or replace a managed duplicate source.

    Overwrite is deliberately restricted to files inside the application-managed
    Knowledge imports folder. Arbitrary user files outside that folder are never
    modified by an ingestion conflict decision.
    """
    service = _knowledge_service(request.app)
    store = service.store
    import_root = (KNOWLEDGE_ROOT / "imports").resolve()
    plan: list[tuple[Path, str | None]] = []
    decision_by_key: dict[tuple[str, str], Any] = {}
    for decision in body.decisions:
        incoming = Path(decision.incoming_path).expanduser().resolve()
        if incoming.suffix.lower() not in {".pdf", ".txt"} or not incoming.is_file():
            raise HTTPException(status_code=404, detail=f"Incoming PDF/TXT file was not found: {incoming}")
        key = (str(incoming).casefold(), str(decision.existing_path).casefold())
        if key in decision_by_key:
            raise HTTPException(status_code=422, detail="A duplicate decision was submitted more than once.")
        decision_by_key[key] = decision
        plan.append((incoming, decision.topic_id))

    current_conflicts = store.find_topic_filename_conflicts(body.library_id, plan)
    conflicts_by_key = {
        (str(Path(item["path"]).resolve()).casefold(), str(Path(item["existing_path"]).resolve()).casefold()): item
        for item in current_conflicts
    }
    if set(decision_by_key) != set(conflicts_by_key):
        raise HTTPException(
            status_code=409,
            detail="The duplicate-file situation changed. Refresh the queue and retry the ingestion operation.",
        )

    # Validate every destructive decision before creating copies or replacing
    # any existing source. A malformed batch must not partially apply choices.
    overwritten_targets: set[str] = set()
    for key, decision in decision_by_key.items():
        incoming = Path(decision.incoming_path).expanduser().resolve()
        existing = Path(decision.existing_path).expanduser().resolve()
        if decision.action != "overwrite":
            continue
        if body.mode == "embed" and incoming.suffix.lower() == ".pdf":
            raise HTTPException(
                status_code=422,
                detail=(f"Cannot overwrite {incoming.name} and run Embed only: the existing parsed TXT sidecar "
                        "would be stale. Choose Parse and Embed, or create a separate copy with a fresh TXT sidecar."),
            )
        if not _path_is_within(existing, import_root):
            raise HTTPException(
                status_code=403,
                detail=(f"Cannot overwrite '{existing}' because it is outside InvenLens-managed imports. "
                        "Create a separate copy instead; the original external file will not be modified."),
            )
        if not existing.is_file() or store.get_document(_stable_document_id(str(existing))) is None:
            raise HTTPException(
                status_code=409,
                detail=f"The existing database entry for '{existing.name}' no longer exists. Refresh and retry.",
            )
        existing_key = str(existing).casefold()
        if existing_key in overwritten_targets:
            raise HTTPException(status_code=422, detail="The same existing file cannot be overwritten more than once in one request.")
        overwritten_targets.add(existing_key)
        if existing.suffix.lower() != incoming.suffix.lower():
            raise HTTPException(status_code=422, detail="A duplicate can only overwrite a file with the same type.")

    copy_batch = uuid.uuid4().hex
    path_map: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    for key, decision in decision_by_key.items():
        conflict = conflicts_by_key[key]
        incoming = Path(decision.incoming_path).expanduser().resolve()
        existing = Path(decision.existing_path).expanduser().resolve()
        if decision.action == "copy":
            destination = import_root / "copies" / copy_batch / uuid.uuid4().hex / _safe_import_filename(
                str(conflict.get("suggested_name") or incoming.name)
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(incoming, destination)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=f"Could not create a managed copy of {incoming.name}: {exc}") from exc
            stat = destination.stat()
            digest = _hash_file(destination)
            store.upsert_imported_source(
                str(destination), digest, destination.suffix.lower().lstrip("."),
                stat.st_size, stat.st_mtime_ns, str(incoming),
            )
            if incoming.suffix.lower() == ".pdf":
                incoming_text = incoming.with_suffix(".txt")
                if incoming_text.is_file():
                    destination_text = destination.with_suffix(".txt")
                    shutil.copy2(incoming_text, destination_text)
                    text_stat = destination_text.stat()
                    store.upsert_imported_source(
                        str(destination_text), _hash_file(destination_text), "txt",
                        text_stat.st_size, text_stat.st_mtime_ns, str(incoming_text),
                    )
            resolved_path = destination.resolve()
            results.append({
                "incoming_path": str(incoming), "path": str(resolved_path),
                "action": "copy", "name": destination.name,
            })
        else:
            temporary = existing.with_name(f".{existing.name}.{uuid.uuid4().hex}.tmp")
            try:
                shutil.copy2(incoming, temporary)
                os.replace(temporary, existing)
            except OSError as exc:
                temporary.unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=f"Could not overwrite the managed file {existing.name}: {exc}") from exc
            stat = existing.stat()
            digest = _hash_file(existing)
            store.upsert_imported_source(
                str(existing), digest, existing.suffix.lower().lstrip("."),
                stat.st_size, stat.st_mtime_ns, str(incoming),
            )
            resolved_path = existing
            results.append({
                "incoming_path": str(incoming), "path": str(resolved_path),
                "action": "overwrite", "name": existing.name,
            })
        path_map[str(incoming).casefold()] = str(resolved_path)

    return {"path_map": path_map, "results": results, "resolved": len(results)}


@router.post("/api/knowledge/imports/rename")
def knowledge_rename_import(body: KnowledgeImportRenameRequest) -> dict[str, Any]:
    """Rename one managed import file without touching the user's original source."""
    import_root = (KNOWLEDGE_ROOT / "imports").resolve()
    source = Path(body.path).expanduser().resolve()
    try:
        source.relative_to(import_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Only files inside the Knowledge imports folder can be renamed here.") from exc
    if not source.is_file() or source.suffix.lower() not in {".pdf", ".txt"}:
        raise HTTPException(status_code=404, detail="The selected imported PDF/TXT file was not found.")
    filename = _safe_import_filename(body.name)
    destination = source.with_name(filename)
    if destination.exists() and destination != source:
        raise HTTPException(status_code=409, detail=f"An imported file named '{filename}' already exists in this source folder.")
    if destination != source:
        os.replace(source, destination)
    return {"path": str(destination.resolve()), "name": destination.name}


@router.post("/api/knowledge/import")
def knowledge_import_paths(body: KnowledgeImportRequest, request: Request) -> dict[str, Any]:
    """Stage Explorer-selected PDF/TXT files, preserving their source directory structure."""
    sources = _collect_import_sources(body.paths)
    store = _knowledge_service(request.app).store
    return _stage_batch(
        KNOWLEDGE_ROOT / "imports", store,
        [{"source_path": source, "original_path": str(source), "relative_path": str(source), "name": source.name}
         for source in sources],
    )


def _require_loopback_file_manager_request(request: Request) -> None:
    """Restrict helper inbox operations to the same host as the local app."""
    host = request.client.host if request.client else ""
    try:
        is_loopback = ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        is_loopback = host == "testclient"
    if not is_loopback:
        raise HTTPException(status_code=403, detail="File-manager imports are accepted only from this computer.")


def _authorize_local_file_manager_helper(request: Request) -> None:
    """Require both a loopback client and the per-user native-helper token."""
    _require_loopback_file_manager_request(request)
    expected = read_import_helper_token(helper_state_root())
    supplied = request.headers.get("X-InvenLens-Import-Token", "")
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        raise HTTPException(status_code=403, detail=(
            "The InvenLens file-manager helper is not authorized. Start InvenLens and reinstall/update "
            "the file-manager integration if the token file is missing."
        ))


@router.post("/api/knowledge/import/local-paths")
def knowledge_import_local_paths(
    body: KnowledgeLocalImportRequest, request: Request,
) -> dict[str, Any]:
    """Stage paths delivered by the authenticated local Explorer/Nautilus/Dolphin helper."""
    _authorize_local_file_manager_helper(request)
    sources = _collect_import_sources(body.paths)
    store = _knowledge_service(request.app).store
    staged = _stage_batch(
        KNOWLEDGE_ROOT / "imports", store,
        [{
            "source_path": source,
            "original_path": str(source),
            "relative_path": str(source),
            "name": source.name,
        } for source in sources],
    )
    record = enqueue_helper_import(KNOWLEDGE_ROOT / "imports", staged)
    return {
        "accepted": True,
        "request_id": record["request_id"],
        "file_count": len(sources),
        "requires_duplicate_decision": bool(staged.get("requires_duplicate_decision")),
        "message": "Import accepted. Complete any duplicate decisions in the InvenLens browser.",
    }


@router.get("/api/knowledge/import/helper-pending")
def knowledge_helper_import_pending(request: Request) -> dict[str, Any]:
    """Return durable local-helper imports for the active browser UI to process."""
    _require_loopback_file_manager_request(request)
    return {"imports": list_pending_helper_imports(KNOWLEDGE_ROOT / "imports")}


@router.post("/api/knowledge/import/helper-ack")
def knowledge_helper_import_ack(
    body: KnowledgeHelperImportAckRequest, request: Request,
) -> dict[str, Any]:
    """Remove a helper inbox item after it is imported, cancelled or reported."""
    _require_loopback_file_manager_request(request)
    removed = acknowledge_helper_import(KNOWLEDGE_ROOT / "imports", body.request_id)
    return {"acknowledged": removed}


@router.post("/api/knowledge/upload")
async def knowledge_upload(
    request: Request,
    files: list[UploadFile] = File(...),
    relative_paths: list[str] = Form(default=[]),
) -> dict[str, Any]:
    """Stage browser-dropped PDFs/TXTs; sidecars will be written beside the mirrored source."""
    if not files:
        raise HTTPException(status_code=400, detail="Drop at least one PDF or TXT file.")
    if len(files) > 500:
        raise HTTPException(status_code=400, detail="A maximum of 500 files can be dropped at once.")

    sources: list[dict[str, Any]] = []
    try:
        for index, upload in enumerate(files):
            filename = _safe_import_filename(upload.filename or "")
            relative = relative_paths[index] if index < len(relative_paths) else filename
            sources.append({
                "stream": upload.file, "name": filename, "relative_path": relative,
                "original_path": None,
            })
        return _stage_batch(
            KNOWLEDGE_ROOT / "imports", _knowledge_service(request.app).store, sources
        )
    finally:
        for upload in files:
            await upload.close()


@router.post("/api/knowledge/import/resolve")
def knowledge_resolve_import(body: KnowledgeImportResolveRequest, request: Request) -> dict[str, Any]:
    """Commit a staged import after per-SHA overwrite/copy decisions."""
    for sha256, choice in body.choices.items():
        if not re.fullmatch(r"[0-9a-f]{64}", sha256) or choice not in {"overwrite", "copy"}:
            raise HTTPException(status_code=422, detail="Duplicate choices must map SHA-256 values to overwrite or copy.")
    return _commit_staged_batch(
        body.batch_id, KNOWLEDGE_ROOT / "imports", _knowledge_service(request.app).store,
        {key.lower(): value for key, value in body.choices.items()},
    )


@router.post("/api/knowledge/import/cancel")
def knowledge_cancel_import(body: KnowledgeImportResolveRequest, request: Request) -> dict[str, Any]:
    """Discard staged files when a user declines duplicate import choices."""
    return {"cancelled": _cancel_staged_batch(body.batch_id, KNOWLEDGE_ROOT / "imports")}


@router.post("/api/knowledge/scan")
def knowledge_scan(body: KnowledgeScanRequest, request: Request) -> dict[str, Any]:
    try:
        entries = _knowledge_service(request.app).scan_sources(body.paths)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not scan selected files: {exc}") from exc
    return {
        "entries": entries,
        "total_files": len(entries),
        "pdf_count": sum(item.get("type") == "PDF" for item in entries),
        "txt_count": sum(item.get("type") == "TXT" for item in entries),
        "total_pages": sum(int(item.get("pages") or 0) for item in entries),
        "invalid_pdf_count": sum(item.get("type") == "PDF" and not item.get("valid") for item in entries),
    }



def _resolve_document_open_target(
    document: dict[str, Any], kind: str, import_root: Path,
) -> tuple[Path, str]:
    """Resolve a document source or parsed TXT strictly through its mirror record."""
    source_type = str(document.get("source_type") or "").casefold()
    if kind == "source":
        if source_type == "pdf":
            raw_path = document.get("original_pdf_path") or document.get("source_path")
            expected_suffix = ".pdf"
            media_type = "application/pdf"
        elif source_type == "txt":
            raw_path = document.get("source_path")
            expected_suffix = ".txt"
            media_type = "text/plain; charset=utf-8"
        else:
            raise HTTPException(status_code=415, detail="Only PDF and TXT documents can be opened.")
    elif kind == "parsed_txt":
        if source_type != "pdf":
            raise HTTPException(status_code=400, detail="Parsed TXT is available only for PDF documents.")
        if str(document.get("parse_status") or "").casefold() != "ready":
            raise HTTPException(status_code=409, detail="The parsed TXT is not available yet. Parse this PDF first.")
        raw_path = document.get("text_path")
        expected_suffix = ".txt"
        media_type = "text/plain; charset=utf-8"
    else:
        raise HTTPException(status_code=400, detail="Unknown document open kind. Use 'source' or 'parsed_txt'.")

    if not raw_path:
        raise HTTPException(status_code=404, detail="The requested mirrored file path is not recorded.")
    try:
        root = import_root.resolve()
        path = Path(str(raw_path)).expanduser().resolve(strict=True)
        relative = path.relative_to(root)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="The requested mirrored file no longer exists.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=403, detail="The requested file is outside the Knowledge mirror.") from exc

    # Staging files are temporary import internals, never user-openable documents.
    if not relative.parts or relative.parts[0].casefold() == ".staging":
        raise HTTPException(status_code=403, detail="Temporary import files cannot be opened.")
    if not path.is_file() or path.suffix.casefold() != expected_suffix:
        raise HTTPException(status_code=404, detail="The requested mirrored file is missing or has an unexpected type.")
    return path, media_type


@router.get("/api/knowledge/documents/{document_id}/open")
def knowledge_open_document(
    document_id: str, request: Request, kind: str = "source",
) -> FileResponse:
    """Stream a mirrored PDF/TXT inline without exposing a filesystem path to the browser."""
    service = _knowledge_service(request.app)
    document = service.store.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    path, media_type = _resolve_document_open_target(
        document, kind, KNOWLEDGE_ROOT / "imports"
    )
    return FileResponse(
        path,
        media_type=media_type,
        filename=path.name,
        content_disposition_type="inline",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )

def _validate_knowledge_model_path(model_path: str) -> str:
    """Resolve an externally selected Knowledge GGUF to its absolute file path."""
    selected_path = Path(model_path).expanduser()
    if selected_path.suffix.lower() != ".gguf":
        raise HTTPException(status_code=400, detail="Please select a GGUF model file (*.gguf).")
    try:
        resolved_path = selected_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Knowledge model file could not be found: {selected_path}",
        ) from exc
    if not resolved_path.is_file():
        raise HTTPException(status_code=400, detail=f"Selected Knowledge model is not a file: {resolved_path}")
    return str(resolved_path)


@router.post("/api/knowledge/browse")
def knowledge_browse(request: Request, kind: str = "documents") -> dict[str, Any]:
    if kind not in {"documents", "folder", "embedder", "reranker"}:
        raise HTTPException(status_code=400, detail="Unknown browse dialog type.")
    try:
        selected = _native_knowledge_dialog(kind)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if kind in {"embedder", "reranker"}:
        if not selected:
            return {"cancelled": True, "selection": None, "model_path": None, "model_name": None}
        try:
            model_path = _validate_knowledge_model_path(str(selected))
        except HTTPException:
            raise
        try:
            from ..model_locations import remember_model_location

            remember_model_location(kind, model_path)
        except (OSError, RuntimeError, ValueError):
            import logging

            logging.getLogger("invenlens.models").exception(
                "Could not remember the selected %s model location: %s", kind, model_path
            )
        return {
            "cancelled": False,
            "selection": model_path,
            "model_path": model_path,
            "model_name": Path(model_path).name,
        }

    return {"selection": selected, "cancelled": not bool(selected)}
