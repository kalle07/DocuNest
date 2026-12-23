"""PDF source conversion orchestration. The PDF parser implementation is external and untouched."""

from __future__ import annotations
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from ..resource_limits import worker_limits
from ..knowledge_common import (
    KnowledgeJobCancelled, _normalise_parser_config,
    _sha256_file_cancellable, _stable_document_id,
)

class IngestionConversionMixin:
    """PDF source conversion orchestration. The PDF parser implementation is external and untouched."""

    def _convert_pdfs(
        self, pdf_paths: list[Path], progress_callback: Any | None = None,
        parser_config: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None, force_reparse: bool = False,
    ) -> tuple[dict[str, Path], dict[str, str]]:
        """Convert a PDF batch in one converter run, retaining page output in memory.

        The parser's bounded ProcessPoolExecutor window distributes page tasks
        across every selected file. Existing up-to-date TXT sidecars are reused, while failed
        or cancelled conversions restore any previous sidecars.
        """
        unique_paths = list(dict.fromkeys(Path(path).expanduser().resolve() for path in pdf_paths))
        if not unique_paths:
            return {}, {}
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeJobCancelled("PDF parsing stopped by user.")

        config_values, requested_cores, config_hash = _normalise_parser_config(parser_config)
        ready: dict[str, Path] = {}
        errors: dict[str, str] = {}
        to_convert: list[Path] = []
        for pdf_path in unique_paths:
            if not pdf_path.is_file():
                errors[str(pdf_path)] = "PDF file no longer exists."
                continue
            txt_path = pdf_path.with_suffix(".txt")
            if force_reparse:
                # Explicit user selection means parse again; do not hash an old
                # sidecar just to prove that it can be reused.
                to_convert.append(pdf_path)
                continue
            document = self.store.get_document(_stable_document_id(str(pdf_path)))
            source_sha256 = _sha256_file_cancellable(pdf_path, cancel_event)
            current_source = bool(
                document and document.get("source_sha256") == source_sha256
            )
            current_txt = bool(
                txt_path.is_file() and document
                and document.get("parsed_sha256") == _sha256_file_cancellable(txt_path, cancel_event)
            )
            current_config = bool(
                document and document.get("parser_config_hash") == config_hash
                and document.get("parse_status") == "ready"
            )
            if (txt_path.is_file() and current_source
                    and txt_path.stat().st_mtime_ns >= pdf_path.stat().st_mtime_ns
                    and current_txt and current_config):
                ready[str(pdf_path)] = txt_path
            else:
                to_convert.append(pdf_path)

        if not to_convert:
            if progress_callback:
                progress_callback(
                    phase="pdf_cached", phase_completed=len(ready), phase_total=len(unique_paths),
                    message=f"PDF parser: reused {len(ready)} up-to-date TXT sidecar(s).",
                )
            return ready, errors

        try:
            from ..pdf_parser.converter import (
                ConversionConfig, PDFConverter, validate_pdfs_parallel,
            )
        except Exception as exc:
            raise RuntimeError(f"PDF converter could not be imported: {exc}") from exc

        validation_started = time.perf_counter()
        validation_limits = worker_limits(
            len(to_convert), requested_cores, memory_per_worker_mb=256, hard_max_workers=12
        )
        validation_workers = max(1, int(validation_limits["workers"]))
        if progress_callback:
            progress_callback(
                phase="pdf_validation", phase_completed=0, phase_total=len(to_convert),
                message=f"PDF batch: validating {len(to_convert)} selected file(s).",
            )
        validated = validate_pdfs_parallel(
            [str(path) for path in to_convert], max_workers=validation_workers
        )
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeJobCancelled("PDF parsing stopped by user.")

        valid_paths: list[Path] = []
        valid_results: list[dict[str, Any]] = []
        total_pages = 0
        for pdf_path, result in zip(to_convert, validated):
            if not result.get("valid"):
                errors[str(pdf_path)] = str(result.get("reason") or "PDF is invalid or protected.")
                continue
            valid_paths.append(pdf_path)
            valid_results.append(result)
            total_pages += int(result.get("page_count") or 0)

        if not valid_paths:
            if progress_callback:
                progress_callback(
                    phase="pdf_validation", phase_completed=len(errors), phase_total=len(unique_paths),
                    elapsed_seconds=time.perf_counter() - validation_started,
                    message=f"PDF batch validation finished: {len(errors)} invalid file(s).",
                )
            return ready, errors

        conversion_limits = worker_limits(
            max(total_pages, len(valid_paths)), requested_cores,
            memory_per_worker_mb=512, hard_max_workers=12,
        )
        conversion_workers = max(1, int(conversion_limits["workers"]))
        if progress_callback and conversion_limits.get("memory_warning"):
            progress_callback(
                phase="warning", phase_completed=0, phase_total=1,
                message=f"WARNING: {conversion_limits['memory_warning']}",
                details={"memory_status": conversion_limits.get("memory_status")},
            )
        backup_paths: dict[str, Path | None] = {}

        def restore_batch_sidecars() -> None:
            for key, backup_path in backup_paths.items():
                target = Path(key).with_suffix(".txt")
                if backup_path and backup_path.exists():
                    os.replace(backup_path, target)
                else:
                    target.unlink(missing_ok=True)

        try:
            for pdf_path in valid_paths:
                if cancel_event is not None and cancel_event.is_set():
                    raise KnowledgeJobCancelled("PDF parsing stopped before conversion began.")
                txt_path = pdf_path.with_suffix(".txt")
                backup_path: Path | None = None
                if txt_path.exists():
                    backup_path = txt_path.with_name(f"{txt_path.name}.knowledge-backup")
                    backup_path.unlink(missing_ok=True)
                    try:
                        shutil.copy2(txt_path, backup_path)
                    except Exception:
                        backup_path.unlink(missing_ok=True)
                        raise
                backup_paths[str(pdf_path)] = backup_path
                if cancel_event is not None and cancel_event.is_set():
                    raise KnowledgeJobCancelled("PDF parsing stopped while preparing sidecar backups.")
        except Exception:
            restore_batch_sidecars()
            raise

        conversion_started = time.perf_counter()
        pages_by_path: dict[str, int] = {}
        aggregate_pages = 0

        def on_pdf_progress(**info: Any) -> None:
            nonlocal aggregate_pages
            raw_path = info.get("pdf_path")
            key = str(Path(raw_path).resolve()) if raw_path else None
            if key is not None:
                pages_by_path[key] = max(pages_by_path.get(key, 0), int(info.get("pages_done") or 0))
                aggregate_pages = sum(pages_by_path.values())
            elapsed = max(time.perf_counter() - conversion_started, 1e-6)
            rate = aggregate_pages / elapsed if aggregate_pages else 0.0
            remaining = max(0, total_pages - aggregate_pages)
            if progress_callback:
                progress_callback(
                    phase="pdf_conversion", phase_completed=aggregate_pages,
                    phase_total=total_pages, rate_per_second=rate, elapsed_seconds=elapsed,
                    message=(
                        f"PDF batch: pages {aggregate_pages}/{total_pages} · "
                        f"{rate:.2f} pages/s · {info.get('pdf_filename', '')}"
                    ),
                    details={
                        **info,
                        "estimated_remaining_seconds": remaining / rate if rate else None,
                        "memory_status": conversion_limits.get("memory_status", "measured"),
                    },
                )

        try:
            converter = PDFConverter(
                ConversionConfig(**config_values), progress_callback=on_pdf_progress,
                stop_flag=cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise KnowledgeJobCancelled("PDF parsing stopped before page extraction began.")
            stats = converter.convert_parallel(
                [str(path) for path in valid_paths], str(valid_paths[0].parent),
                cores=conversion_workers, output_in_source_dir=True,
                pre_validated=valid_results,
            )
        except Exception:
            restore_batch_sidecars()
            raise

        if cancel_event is not None and cancel_event.is_set():
            restore_batch_sidecars()
            raise KnowledgeJobCancelled("PDF parsing stopped by user.")

        # A fresh sidecar is not sufficient: the converter can write partial
        # output when one or more pages fail. Never pass such a file to indexing.
        valid_path_stems: dict[str, int] = {}
        for pdf_path in valid_paths:
            valid_path_stems[pdf_path.stem] = valid_path_stems.get(pdf_path.stem, 0) + 1

        per_file_stats = (stats or {}).get("per_file", {})
        expected_pages_by_path = {
            str(pdf_path): int(validation.get("page_count") or 0)
            for pdf_path, validation in zip(valid_paths, valid_results)
        }
        for pdf_path in valid_paths:
            key = str(pdf_path)
            txt_path = pdf_path.with_suffix(".txt")
            backup_path = backup_paths[key]
            result_key = (
                pdf_path.stem if valid_path_stems[pdf_path.stem] == 1
                else f"{pdf_path.stem}::{pdf_path.resolve()}"
            )
            file_stats = per_file_stats.get(result_key) or {}
            expected_pages = expected_pages_by_path.get(key, 0)
            pages_processed = int(file_stats.get("pages_processed") or 0)
            pages_failed = int(file_stats.get("pages_failed") or 0)
            incomplete = (
                not file_stats
                or pages_failed > 0
                or (expected_pages > 0 and pages_processed != expected_pages)
            )
            if (not txt_path.is_file()
                    or txt_path.stat().st_mtime_ns < pdf_path.stat().st_mtime_ns
                    or incomplete):
                detail = (
                    f"Parsed {pages_processed}/{expected_pages} pages with {pages_failed} failed."
                    if incomplete else "PDF conversion did not produce a fresh TXT sidecar."
                )
                errors[key] = f"PDF conversion incomplete; refusing to index. {detail}"
                if backup_path and backup_path.exists():
                    os.replace(backup_path, txt_path)
                else:
                    txt_path.unlink(missing_ok=True)
                continue
            if backup_path:
                backup_path.unlink(missing_ok=True)
            ready[key] = txt_path

        if progress_callback:
            stats_info = stats or {}
            progress_callback(
                phase="pdf_batch_completed", phase_completed=len(ready) + len(errors),
                phase_total=len(unique_paths), elapsed_seconds=time.perf_counter() - conversion_started,
                message=(f"PDF batch completed: {len(ready)} parsed/cached · "
                         f"{len(errors)} errors · {stats_info.get('total_pages', 0)} pages."),
                details={"stats": stats_info, "pdf_count": len(unique_paths)},
            )
        return ready, errors

    def _convert_pdf(
        self, pdf_path: Path, progress_callback: Any | None = None,
        parser_config: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None, force_reparse: bool = False,
    ) -> Path:
        txt_path = pdf_path.with_suffix(".txt")
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeJobCancelled("PDF parsing stopped before source validation.")
        config_values, requested_cores, config_hash = _normalise_parser_config(parser_config)
        existing_document = (
            None if force_reparse
            else self.store.get_document(_stable_document_id(str(pdf_path)))
        )
        source_sha256 = _sha256_file_cancellable(pdf_path, cancel_event)
        txt_hash_matches = bool(
            not force_reparse and txt_path.is_file() and existing_document
            and existing_document.get("parsed_sha256") == _sha256_file_cancellable(txt_path, cancel_event)
        )
        parser_settings_match = bool(
            not force_reparse and existing_document
            and existing_document.get("parser_config_hash") == config_hash
            and existing_document.get("parse_status") == "ready"
        )
        source_hash_matches = bool(
            not force_reparse and existing_document
            and existing_document.get("source_sha256") == source_sha256
        )
        if (not force_reparse and source_hash_matches and txt_path.is_file()
                and txt_path.stat().st_mtime_ns >= pdf_path.stat().st_mtime_ns
                and txt_hash_matches and parser_settings_match):
            if progress_callback:
                progress_callback(phase="pdf_cached", phase_completed=1, phase_total=1,
                                  message=f"PDF parser: using up-to-date TXT ({txt_path.stat().st_size / 1024:.1f} KiB).")
            return txt_path

        single_pdf_limits = worker_limits(
            max(1, requested_cores or 12), requested_cores,
            memory_per_worker_mb=512, hard_max_workers=12,
        )
        conversion_workers = max(1, int(single_pdf_limits["workers"]))
        if progress_callback and single_pdf_limits.get("memory_warning"):
            progress_callback(
                phase="warning", phase_completed=0, phase_total=1,
                message=f"WARNING: {single_pdf_limits['memory_warning']}",
                details={"memory_status": single_pdf_limits.get("memory_status")},
            )
        try:
            from ..pdf_parser.converter import ConversionConfig, PDFConverter
        except Exception as exc:
            raise RuntimeError(f"PDF converter could not be imported: {exc}") from exc

        if progress_callback:
            progress_callback(
                phase="pdf_validation", phase_completed=0, phase_total=1,
                message="PDF parser: validating file, checking pages and preparing extraction workers.",
            )

        conversion_started = time.perf_counter()

        def on_pdf_progress(**info: Any) -> None:
            pages_done = int(info.get("pages_done") or 0)
            total_pages = int(info.get("total_pages") or 0)
            elapsed = max(time.perf_counter() - conversion_started, 1e-6)
            pages_per_second = pages_done / elapsed if pages_done else 0.0
            remaining_pages = max(0, total_pages - pages_done)
            eta_seconds = remaining_pages / pages_per_second if pages_per_second > 0 else None
            if progress_callback:
                progress_callback(
                    phase="pdf_conversion", phase_completed=pages_done, phase_total=total_pages,
                    rate_per_second=pages_per_second, elapsed_seconds=elapsed,
                    message=(f"PDF parser: pages {pages_done}/{total_pages} · "
                             f"{pages_per_second:.2f} pages/s · "
                             f"images {info.get('images_saved', 0)} · "
                             f"drawings {info.get('drawings_saved', 0)} · "
                             f"formulas {info.get('formulas_saved', 0)}"),
                    details={**info, "pages_per_second": pages_per_second,
                             "estimated_remaining_seconds": eta_seconds},
                )

        # Keep an existing TXT sidecar intact if the user stops a partial parse.
        backup_path: Path | None = None
        if txt_path.exists():
            backup_path = txt_path.with_name(f"{txt_path.name}.knowledge-backup")
            backup_path.unlink(missing_ok=True)
            try:
                shutil.copy2(txt_path, backup_path)
            except Exception:
                backup_path.unlink(missing_ok=True)
                raise
        if cancel_event is not None and cancel_event.is_set():
            if backup_path and backup_path.exists():
                os.replace(backup_path, txt_path)
            raise KnowledgeJobCancelled("PDF parsing stopped before page extraction began.")
        try:
            config = ConversionConfig(**config_values)
            converter = PDFConverter(
                config, progress_callback=on_pdf_progress, stop_flag=cancel_event
            )
            if cancel_event is not None and cancel_event.is_set():
                raise KnowledgeJobCancelled("PDF parsing stopped before page extraction began.")
            stats = converter.convert_parallel(
                [str(pdf_path)], str(pdf_path.parent),
                cores=conversion_workers,
                output_in_source_dir=True,
            )
        except Exception:
            if backup_path and backup_path.exists():
                os.replace(backup_path, txt_path)
            else:
                txt_path.unlink(missing_ok=True)
            raise
        elapsed = time.perf_counter() - conversion_started
        if cancel_event is not None and cancel_event.is_set():
            if backup_path and backup_path.exists():
                os.replace(backup_path, txt_path)
            else:
                txt_path.unlink(missing_ok=True)
            raise KnowledgeJobCancelled("PDF parsing stopped by user.")
        file_stats = next(iter((stats or {}).get("per_file", {}).values()), {})
        pages_processed = int(file_stats.get("pages_processed") or 0)
        pages_expected = int(file_stats.get("pages_expected") or 0)
        pages_failed = int(file_stats.get("pages_failed") or 0)
        incomplete = (
            not file_stats or pages_failed > 0
            or (pages_expected > 0 and pages_processed != pages_expected)
        )
        if (not txt_path.is_file() or txt_path.stat().st_mtime_ns < pdf_path.stat().st_mtime_ns
                or incomplete):
            if backup_path and backup_path.exists():
                os.replace(backup_path, txt_path)
            else:
                txt_path.unlink(missing_ok=True)
            raise RuntimeError(
                "PDF conversion incomplete; refusing to index. "
                f"Parsed {pages_processed}/{pages_expected} pages with {pages_failed} failed."
            )
        if backup_path and backup_path.exists():
            backup_path.unlink(missing_ok=True)
        if progress_callback:
            pages = int(file_stats.get("pages_processed") or (stats or {}).get("total_pages") or 0)
            pages_per_second = pages / max(elapsed, 1e-6) if pages else 0.0
            progress_callback(
                phase="pdf_completed", phase_completed=pages or 1, phase_total=pages or 1,
                rate_per_second=pages_per_second, elapsed_seconds=elapsed,
                message=(f"PDF parsed: {pages} pages · {pages_per_second:.2f} pages/s · "
                         f"{file_stats.get('word_count', 0):,} words · "
                         f"{file_stats.get('char_count', 0):,} characters · "
                         f"{stats.get('images_saved', 0):,} images · "
                         f"{stats.get('drawings_saved', 0):,} drawings · "
                         f"{stats.get('formulas_saved', 0):,} formulas · {elapsed:.1f}s · "
                         f"TXT {txt_path.stat().st_size / 1024:.1f} KiB"),
                details={"stats": stats, "txt_path": str(txt_path),
                         "pages_per_second": pages_per_second, "estimated_remaining_seconds": 0.0},
            )
        return txt_path
