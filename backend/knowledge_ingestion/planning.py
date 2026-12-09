"""Source discovery, validation summaries and topic-aware ingestion plans."""

from __future__ import annotations
from pathlib import Path
from typing import Any
from ..knowledge_common import _sha256_file
from ..resource_limits import worker_limits

class IngestionPlanningMixin:
    """Source discovery, validation summaries and topic-aware ingestion plans."""

    def _build_ingestion_plan(
        self, paths: list[str], library_id: str, topic_id: str | None = None,
        mode: str = "parse_and_embed", exclude_paths: list[str] | None = None,
    ) -> list[tuple[Path, str | None]]:
        """Expand files and preserve each selected folder's relative topic tree."""
        selected_files: dict[str, Path] = {}
        selected_directories: list[Path] = []
        for raw in paths:
            path = Path(raw).expanduser().resolve()
            if path.is_dir():
                selected_directories.append(path)
            elif path.is_file() and path.suffix.lower() in {".pdf", ".txt"}:
                selected_files[str(path)] = path

        # Keep only outermost selected directories. Selecting a parent and one
        # of its child folders should not create duplicate paths or flattening.
        directory_roots: list[Path] = []
        for candidate in sorted(set(selected_directories), key=lambda item: (len(item.parts), str(item).casefold())):
            if not any(candidate == root or root in candidate.parents for root in directory_roots):
                directory_roots.append(candidate)

        for root in directory_roots:
            for file_path in root.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in {".pdf", ".txt"}:
                    resolved = file_path.resolve()
                    selected_files[str(resolved)] = resolved

        excluded = {str(Path(item).expanduser().resolve()).casefold() for item in (exclude_paths or [])}
        ordered_files = [path for path in selected_files.values() if str(path).casefold() not in excluded]
        if mode == "parse":
            ordered_files = [path for path in ordered_files if path.suffix.lower() == ".pdf"]
        ordered_files.sort(key=lambda item: str(item).casefold())
        selected_pdf_stems = {
            str(path.with_suffix("")).casefold() for path in ordered_files if path.suffix.lower() == ".pdf"
        }
        ordered_files = [
            path for path in ordered_files
            if not (path.suffix.lower() == ".txt" and str(path.with_suffix("")).casefold() in selected_pdf_stems)
        ]

        # When a folder is imported, its descendant directories become virtual
        # topics. Files directly in the chosen folder use the chosen topic (or
        # remain unassigned); no source files are moved or copied.
        plan: list[tuple[Path, str | None]] = []
        topic_cache: dict[tuple[str | None, str], str] = {}
        for file_path in ordered_files:
            containing_roots = [root for root in directory_roots if root == file_path or root in file_path.parents]
            target_topic_id = topic_id
            if containing_roots:
                root = max(containing_roots, key=lambda item: len(item.parts))
                relative_parent = file_path.parent.relative_to(root)
                for folder_name in relative_parent.parts:
                    cache_key = (target_topic_id, folder_name.casefold())
                    cached_topic_id = topic_cache.get(cache_key)
                    if cached_topic_id is None:
                        topic = self.store.get_or_create_topic(library_id, folder_name, target_topic_id)
                        cached_topic_id = topic["id"]
                        topic_cache[cache_key] = cached_topic_id
                    target_topic_id = cached_topic_id
            plan.append((file_path, target_topic_id))
        return plan

    def scan_sources(self, paths: list[str]) -> list[dict[str, Any]]:
        """Expand selected files/folders and return original-GUI style scan rows."""
        candidates: dict[str, Path] = {}
        for raw in paths:
            path = Path(raw).expanduser().resolve()
            if path.is_dir():
                for item in path.rglob("*"):
                    if item.is_file() and item.suffix.lower() in {".pdf", ".txt"}:
                        resolved = item.resolve()
                        candidates[str(resolved).casefold()] = resolved
            elif path.is_file() and path.suffix.lower() in {".pdf", ".txt"}:
                candidates[str(path).casefold()] = path
        files = sorted(candidates.values(), key=lambda item: str(item).casefold())
        pdf_paths = [path for path in files if path.suffix.lower() == ".pdf"]
        validation: dict[str, dict[str, Any]] = {}
        if pdf_paths:
            try:
                from ..pdf_parser.converter import validate_pdfs_parallel
                limits = worker_limits(
                    len(pdf_paths), memory_per_worker_mb=256, hard_max_workers=12
                )
                scanned = validate_pdfs_parallel(
                    [str(path) for path in pdf_paths], max_workers=max(1, int(limits["workers"]))
                )
                validation = {str(path): result for path, result in zip(pdf_paths, scanned)}
            except Exception as exc:
                validation = {str(path): {
                    "filename": path.name,
                    "path": str(path),
                    "valid": False,
                    "page_count": None,
                    "reason": f"PDF validator unavailable: {type(exc).__name__}: {exc}",
                    "is_repaired": False,
                    "is_protected": False,
                    "word_count": None,
                    "metadata": {},
                } for path in pdf_paths}
        rows: list[dict[str, Any]] = []
        for path in files:
            source_hash = _sha256_file(path)
            source_stat = path.stat()
            self.store.upsert_imported_source(
                str(path), source_hash, path.suffix.lower().lstrip("."),
                source_stat.st_size, source_stat.st_mtime_ns,
            )
            if path.suffix.lower() == ".pdf":
                info = validation.get(str(path), {})
                valid = bool(info.get("valid"))
                page_count = info.get("page_count")
                metadata = info.get("metadata") if isinstance(info.get("metadata"), dict) else {}
                validator_result = {
                    "filename": str(info.get("filename") or path.name),
                    "path": str(info.get("path") or path),
                    "valid": valid,
                    "page_count": page_count,
                    "reason": info.get("reason"),
                    "is_repaired": bool(info.get("is_repaired")),
                    "is_protected": bool(info.get("is_protected")),
                    "word_count": info.get("word_count"),
                    "metadata": metadata,
                }
                text_path = path.with_suffix(".txt")
                txt_fresh = text_path.is_file() and text_path.stat().st_mtime_ns >= path.stat().st_mtime_ns
                rows.append({
                    "path": str(path), "name": path.name, "type": "PDF",
                    "sha256": source_hash,
                    "source_sha256": source_hash,
                    # Keep the queue's established field names and expose the
                    # complete validator payload so no PDFValidator result is
                    # lost between scanning and rendering.
                    "pages": int(page_count or 0),
                    "page_count": page_count,
                    "word_count": validator_result["word_count"],
                    "status": ("TXT exists" if txt_fresh else "Ready to parse") if valid else "Invalid PDF",
                    "valid": valid,
                    "reason": str(info.get("reason") or ""),
                    "is_protected": validator_result["is_protected"],
                    "is_repaired": validator_result["is_repaired"],
                    "metadata": metadata,
                    "pdf_validator": validator_result,
                    # These are parser output counts, not PDFValidator counts.
                    # Unknown until conversion; do not present false zeroes.
                    "images_saved": None,
                    "drawings_saved": None,
                    "formulas_saved": None,
                    "txt_exists": text_path.is_file(), "txt_fresh": txt_fresh,
                    "size_bytes": path.stat().st_size,
                })
            else:
                size = path.stat().st_size
                rows.append({"path": str(path), "name": path.name, "type": "TXT", "pages": None,
                             "sha256": source_hash, "source_sha256": source_hash,
                             "status": "Ready to embed", "valid": True, "reason": "",
                             "size_bytes": size})
        return rows

    @staticmethod
    def _flatten_topics(topics: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Flatten a nested topic tree without relying on an instance context."""
        output: list[dict[str, Any]] = []
        pending = list(reversed(topics))
        while pending:
            topic = pending.pop()
            output.append(topic)
            pending.extend(reversed(topic.get("children", [])))
        return output
