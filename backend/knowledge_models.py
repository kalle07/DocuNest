"""Embedding model and independent reranker lifecycle operations."""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Callable

from .gpu_lifecycle import GPU_LIFECYCLE_LOCK
from .knowledge_common import (
    DEFAULT_CHUNK_SIZE, DEFAULT_EMBEDDER_NAME, DEFAULT_OVERLAP,
    DEFAULT_RERANKER_NAME, PROJECT_ROOT, _normalise_vector,
)
from .embedder_registry import DEFAULT_EMBEDDING_CONFIG, normalize_embedding_config
from .operations import OperationCancelledError
from .model_paths import KNOWLEDGE_MODELS_DIR


class EmbedderNativeLoadError(RuntimeError):
    """The native llama.cpp embedding constructor failed after validation."""


class KnowledgeModelMixin:
    """Mixin for model operations."""

    @staticmethod
    def _check_operation(operation_check: Callable[[], None] | None) -> None:
        """Run an optional cooperative cancellation checkpoint."""
        if callable(operation_check):
            operation_check()

    @staticmethod
    def _commit_operation(
        operation_commit: Callable[[Callable[[], None]], bool] | None,
        action: Callable[[], None],
    ) -> None:
        """Cross the non-cancellable publication boundary before changing active state."""
        if callable(operation_commit):
            if not operation_commit(action):
                raise OperationCancelledError("Knowledge model operation was cancelled before commit.")
        else:
            action()

    @classmethod
    def _close_unpublished_model(cls, model: Any) -> None:
        """Release a constructed model which was cancelled before publication."""
        try:
            cls._close_native_model(model)
        except Exception as exc:
            raise RuntimeError(
                f"A cancelled Knowledge model was constructed but could not be closed safely: {exc}"
            ) from exc

    @staticmethod
    def _load_llama_embedding(
        path: str, *, reranker: bool = False, n_gpu_layers: int = -1,
        embedding_config: dict[str, Any] | None = None,
    ) -> Any:
        model_path = Path(path).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        try:
            from llama_cpp.llama_embedding import LlamaEmbedding
            import llama_cpp
        except Exception as exc:
            try:
                installed_version = package_version("llama-cpp-python")
            except PackageNotFoundError:
                installed_version = "not installed"
            raise RuntimeError(
                "Could not import llama_cpp.llama_embedding.LlamaEmbedding "
                f"(llama-cpp-python version: {installed_version}): {type(exc).__name__}: {exc}"
            ) from exc
        if reranker:
            pooling = getattr(llama_cpp, "LLAMA_POOLING_TYPE_RANK", None)
            if pooling is None:
                raise RuntimeError("This llama-cpp-python build does not expose LLAMA_POOLING_TYPE_RANK.")
            kwargs = {"pooling_type": pooling, "n_ctx": 2048}
        else:
            config = normalize_embedding_config(embedding_config)
            pooling_names = {
                "mean": "LLAMA_POOLING_TYPE_MEAN",
                "cls": "LLAMA_POOLING_TYPE_CLS",
                "last": "LLAMA_POOLING_TYPE_LAST",
            }
            pooling = getattr(llama_cpp, pooling_names[config["pooling_type"]], None)
            if pooling is None:
                raise RuntimeError(
                    f"This llama-cpp-python build does not expose {pooling_names[config['pooling_type']]} ."
                )
            kwargs = {"pooling_type": pooling, "n_ctx": config["embedding_context"]}
        config = normalize_embedding_config(embedding_config) if not reranker else None
        # Keep runtime placement independent from vector identity. Embedding
        # batch/pooling settings come from the registered configuration.
        kwargs.update({
            "model_path": str(model_path), "n_gpu_layers": int(n_gpu_layers),
            "n_batch": config["embedding_batch_size"] if config else 2048,
            "n_ubatch": config["embedding_micro_batch_size"] if config else 2048,
            "n_threads": max(1, os.cpu_count() or 8),
            "use_mmap": True, "use_mlock": False,
            "flash_attn": False, "verbose": False, "embeddings": True,
        })
        # Match the original add-on ingestion loader exactly: it used n_ctx=4096
        # and did not pass n_ctx_seq or n_tokens to LlamaEmbedding.
        return LlamaEmbedding(**kwargs)


    @staticmethod
    def _model_identity(path: str) -> str:
        """Identify the fixed embedding GGUF without hashing a multi-GB file."""
        model_path = Path(path).expanduser().resolve()
        try:
            stat = model_path.stat()
            signature = f"{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            signature = "unavailable"
        return f"{model_path.name.casefold()}|{signature}"


    @staticmethod
    def _close_native_model(model: Any) -> None:
        close = getattr(model, "close", None)
        if callable(close):
            close()


    def load_embedder(
        self, path: str, n_gpu_layers: int = -1, *,
        requested_gpu_layers: int | None = None,
        embedding_config: dict[str, Any] | None = None,
        registered_embedder_id: str | None = None,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
        operation_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Load exactly one registered embedder with cooperative cancellation."""
        self._check_operation(operation_check)
        if getattr(self, "registry_enabled", False):
            if registered_embedder_id:
                registration = self.store.get_embedder(registered_embedder_id)
                if registration is None:
                    raise KeyError("Registered embedder was not found during model activation.")
                if Path(path).expanduser().resolve() != Path(registration["model_path"]).expanduser().resolve():
                    raise ValueError("The requested model path does not match the registered embedder.")
            else:
                registration = self.register_embedder(
                    path, embedding_config, operation_check=operation_check,
                    operation_progress=operation_progress,
                )
            identity = str(registration["id"])
            embedding_config = dict(registration.get("config") or DEFAULT_EMBEDDING_CONFIG)
        else:
            identity = self._model_identity(path)
            indexed_identity = self.store._parse_setting(self.store.settings().get("indexed_embedder_identity"))
            if indexed_identity and indexed_identity != identity:
                raise ValueError(
                    "This knowledge index was created with a different embedder file. "
                    "Select the original embedder to keep document and query vectors compatible."
                )
            embedding_config = normalize_embedding_config(embedding_config)
        effective = int(n_gpu_layers)
        requested = int(effective if requested_gpu_layers is None else requested_gpu_layers)
        resolved_path = str(Path(path).expanduser().resolve())
        if callable(operation_progress):
            operation_progress({
                "stage": "waiting_for_model_locks", "model_path": resolved_path,
                "device": "CPU" if effective == 0 else "GPU", "gpu_layers": effective,
            })
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock, self.embedder_lock:
            self._check_operation(operation_check)
            if callable(operation_progress):
                operation_progress({"stage": "model_locks_acquired"})
            if (
                self.embedder is not None
                and self.embedder_path == resolved_path
                and self.embedder_identity == identity
                and self.embedding_config == dict(embedding_config or DEFAULT_EMBEDDING_CONFIG)
                and self.embedder_gpu_layers == effective
            ):
                return {
                    "loaded": True, "already_loaded": True,
                    "model_name": (registration.get("model_name") if getattr(self, "registry_enabled", False)
                                   else Path(resolved_path).name),
                    "embedder_id": identity if getattr(self, "registry_enabled", False) else None,
                    "model_path": resolved_path, "gpu_layers": effective,
                    "requested_gpu_layers": requested,
                    "device": "CPU" if effective == 0 else "GPU",
                    "cpu_threads": max(1, os.cpu_count() or 8),
                }

            old = self.embedder
            if old is not None:
                if callable(operation_progress):
                    operation_progress({"stage": "closing_previous_model"})
                # Native close cannot be force-interrupted. Stop may arrive while
                # close runs; the old instance is cleared immediately afterward.
                self._close_native_model(old)
            self.embedder = None
            self.embedder_path = None
            self.embedder_identity = None
            self.embedder_dimension = None
            self.embedder_gpu_layers = None
            self.embedder_requested_gpu_layers = None
            self._check_operation(operation_check)

            if callable(operation_progress):
                operation_progress({
                    "stage": "native_constructor_start",
                    "model_path": resolved_path,
                    "device": "CPU" if effective == 0 else "GPU",
                    "gpu_layers": effective,
                    "message": (
                        "Starting llama-cpp-python embedding model construction. "
                        "The native constructor does not expose intermediate progress."
                    ),
                })
            try:
                if getattr(self, "registry_enabled", False):
                    model = self._load_llama_embedding(
                        resolved_path, n_gpu_layers=effective, embedding_config=embedding_config
                    )
                else:
                    model = self._load_llama_embedding(resolved_path, n_gpu_layers=effective)
            except Exception as exc:
                # A constructor may fail at the same time Stop is requested;
                # report cancellation when it won, otherwise preserve the full
                # exception type/message for the UI and backend log.
                self._check_operation(operation_check)
                device = "CPU" if effective == 0 else "GPU"
                diagnostic = (
                    f"llama-cpp-python failed to construct embedder '{Path(resolved_path).name}' "
                    f"on {device} (n_gpu_layers={effective}): {type(exc).__name__}: {exc}"
                )
                if effective != 0:
                    diagnostic += " Retry with Load-CPU to distinguish a CUDA/VRAM problem from a model-format problem."
                raise EmbedderNativeLoadError(diagnostic) from exc
            if callable(operation_progress):
                operation_progress({"stage": "native_constructor_complete"})

            try:
                # A native constructor cannot be interrupted. If Stop arrived
                # while it ran, dispose of the unpublished instance safely.
                self._check_operation(operation_check)
            except OperationCancelledError:
                self._close_unpublished_model(model)
                raise

            if getattr(self, "registry_enabled", False):
                registered_dimension = self.store.get_embedder(identity)
                stored_dimension = (registered_dimension or {}).get("embedding_dimension")
            else:
                stored_dimension = self.store._parse_setting(self.store.settings().get("embedding_dimension"))
            try:
                dimension = int(stored_dimension) if stored_dimension else None
            except (TypeError, ValueError):
                dimension = None

            if callable(operation_progress):
                operation_progress({"stage": "publishing_model"})

            def publish_model() -> None:
                self.embedder = model
                self.embedder_path = resolved_path
                self.embedder_identity = identity
                self.embedding_config = dict(embedding_config or DEFAULT_EMBEDDING_CONFIG)
                self.pending_embedder_id = identity if getattr(self, "registry_enabled", False) else None
                self.embedder_gpu_layers = effective
                self.embedder_requested_gpu_layers = requested
                self.embedder_dimension = dimension
                self.store.set_setting("embedder_path", resolved_path)
                self.store.set_setting("embedder_gpu_layers", effective)
                self.store.set_setting("embedder_gpu_layers_requested", requested)

            try:
                self._commit_operation(operation_commit, publish_model)
            except OperationCancelledError:
                self._close_unpublished_model(model)
                raise
            if callable(operation_progress):
                operation_progress({"stage": "model_loaded", "device": "CPU" if effective == 0 else "GPU"})
        return {
            "loaded": True, "already_loaded": False,
            "model_name": (registration.get("model_name") if getattr(self, "registry_enabled", False)
                           else Path(resolved_path).name),
            "embedder_id": identity if getattr(self, "registry_enabled", False) else None,
            "model_path": resolved_path,
            "gpu_layers": effective, "requested_gpu_layers": requested,
            "device": "CPU" if effective == 0 else "GPU",
            "cpu_threads": max(1, os.cpu_count() or 8),
        }


    def _embed_text(self, text: str, *, purpose: str) -> list[float]:
        """Embed text using the active model's registered prefix/normalization."""
        if self.embedder is None:
            raise RuntimeError("No embedder is loaded.")
        config = dict(getattr(self, "embedding_config", None) or DEFAULT_EMBEDDING_CONFIG)
        prefix = config.get("document_prefix" if purpose == "document" else "query_prefix", "")
        raw = self.embedder.embed(f"{prefix}{text}")
        return _normalise_vector(raw, normalize=config.get("normalization", "l2") == "l2")

    def load_reranker(
        self, path: str, n_gpu_layers: int = -1, *,
        requested_gpu_layers: int | None = None,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> dict[str, Any]:
        """Load exactly one independent reranker with cooperative cancellation."""
        self._check_operation(operation_check)
        effective = int(n_gpu_layers)
        requested = int(effective if requested_gpu_layers is None else requested_gpu_layers)
        resolved_path = str(Path(path).expanduser().resolve())
        with GPU_LIFECYCLE_LOCK, self.index_lock, self.reranker_lock:
            self._check_operation(operation_check)
            if (
                self.reranker is not None
                and self.reranker_path == resolved_path
                and self.reranker_gpu_layers == effective
            ):
                return {
                    "loaded": True, "already_loaded": True,
                    "model_name": Path(resolved_path).name,
                    "model_path": resolved_path, "gpu_layers": effective,
                    "requested_gpu_layers": requested,
                    "device": "CPU" if effective == 0 else "GPU",
                    "cpu_threads": max(1, os.cpu_count() or 8),
                }

            old = self.reranker
            if old is not None:
                self._close_native_model(old)
            self.reranker = None
            self.reranker_path = None
            self.reranker_gpu_layers = None
            self.reranker_requested_gpu_layers = None
            self._check_operation(operation_check)

            try:
                model = self._load_llama_embedding(
                    resolved_path, reranker=True, n_gpu_layers=effective
                )
            except Exception:
                self._check_operation(operation_check)
                raise
            try:
                self._check_operation(operation_check)
            except OperationCancelledError:
                self._close_unpublished_model(model)
                raise

            def publish_model() -> None:
                self.reranker = model
                self.reranker_path = resolved_path
                self.reranker_gpu_layers = effective
                self.reranker_requested_gpu_layers = requested
                self.store.set_setting("reranker_path", resolved_path)
                self.store.set_setting("reranker_gpu_layers", effective)
                self.store.set_setting("reranker_gpu_layers_requested", requested)

            try:
                self._commit_operation(operation_commit, publish_model)
            except OperationCancelledError:
                self._close_unpublished_model(model)
                raise
        return {
            "loaded": True, "already_loaded": False,
            "model_name": Path(resolved_path).name, "model_path": resolved_path,
            "gpu_layers": effective, "requested_gpu_layers": requested,
            "device": "CPU" if effective == 0 else "GPU",
            "cpu_threads": max(1, os.cpu_count() or 8),
        }


    def unload_reranker(
        self, *, operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> None:
        """Unload the independent reranker at a non-cancellable cleanup boundary."""
        with GPU_LIFECYCLE_LOCK, self.index_lock, self.reranker_lock:
            self._check_operation(operation_check)

            def unload() -> None:
                model = self.reranker
                if model is not None:
                    self._close_native_model(model)
                self.reranker = None
                self.reranker_path = None
                self.reranker_gpu_layers = None
                self.reranker_requested_gpu_layers = None

            self._commit_operation(operation_commit, unload)


    def unload_embedder(
        self, *, operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> None:
        """Unload the active embedder at a non-cancellable cleanup boundary."""
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock, self.embedder_lock:
            self._check_operation(operation_check)

            def unload() -> None:
                model = self.embedder
                if model is not None:
                    self._close_native_model(model)
                self.embedder = None
                self.embedder_path = None
                self.embedder_identity = None
                self.embedder_dimension = None
                self.embedder_gpu_layers = None
                self.embedder_requested_gpu_layers = None

            self._commit_operation(operation_commit, unload)


    def close(self) -> None:
        # Stop ingestion before acquiring index/model locks: the active worker
        # may currently hold index_lock while finishing a page or embedding chunk.
        shutdown_ingestion = getattr(self, "shutdown_ingestion", None)
        if callable(shutdown_ingestion):
            shutdown_ingestion()
        # Keep the same lock order as activation/model switching. The embedder
        # unload path re-enters these RLocks, so shutdown remains safe while a
        # concurrent library activation cannot deadlock against close().
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock:
            self.unload_reranker()
            self.unload_embedder()
            with self._vector_db_lock:
                connection, self._vector_db_connection = self._vector_db_connection, None
                self._chunks_table = None
                close = getattr(connection, "close", None)
                if callable(close):
                    close()


    def _resolve_startup_model_path(self, setting_key: str, default_name: str) -> str | None:
        """Resolve the saved file first, then the dedicated Knowledge model folder."""
        saved = self.store._parse_setting(self.store.settings().get(setting_key))
        candidates: list[Path] = []
        if isinstance(saved, str) and saved.strip():
            saved_path = Path(saved).expanduser()
            if saved_path.is_absolute():
                candidates.append(saved_path)
            else:
                candidates.extend((PROJECT_ROOT / saved_path, Path.cwd() / saved_path))

        # New canonical location, followed by legacy locations for existing installs.
        for candidate in (
            KNOWLEDGE_MODELS_DIR / default_name,
            PROJECT_ROOT / "models" / default_name,
            PROJECT_ROOT / default_name,
            Path.cwd() / "models" / "embedder" / default_name,
            Path.cwd() / "models" / default_name,
            Path.cwd() / default_name,
        ):
            if candidate not in candidates:
                candidates.append(candidate)

        for candidate in candidates:
            try:
                if candidate.is_file():
                    return str(candidate.resolve())
            except OSError:
                continue
        return None


    def restore_saved_models_on_startup(self) -> dict[str, dict[str, Any]]:
        """Restore the selected library's embedder and the independent reranker."""
        if getattr(self, "registry_enabled", False):
            active_library_id = self.store._parse_setting(
                self.store.settings().get("active_library_id")
            )
            if active_library_id:
                with self._startup_models_lock:
                    self.startup_model_status["embedder"] = {
                        "status": "loading", "message": "Restoring the selected library embedder…"
                    }
                try:
                    result = self.activate_library(str(active_library_id))
                    with self._startup_models_lock:
                        self.startup_model_status["embedder"] = {
                            "status": "loaded",
                            "message": f"Loaded {result['embedder_name']} for {result['library_name']}",
                        }
                except FileNotFoundError as exc:
                    with self._startup_models_lock:
                        self.startup_model_status["embedder"] = {"status": "not_found", "message": str(exc)}
                except Exception as exc:
                    with self._startup_models_lock:
                        self.startup_model_status["embedder"] = {
                            "status": "failed", "message": f"{type(exc).__name__}: {exc}"
                        }
            else:
                with self._startup_models_lock:
                    self.startup_model_status["embedder"] = {
                        "status": "not_selected",
                        "message": "Select a library to load its assigned embedder.",
                    }
            specifications = (
                ("reranker", "reranker_path", DEFAULT_RERANKER_NAME, self.load_reranker,
                 "reranker_gpu_layers_requested"),
            )
        else:
            specifications = (
                ("embedder", "embedder_path", DEFAULT_EMBEDDER_NAME, self.load_embedder,
                 "embedder_gpu_layers_requested"),
                ("reranker", "reranker_path", DEFAULT_RERANKER_NAME, self.load_reranker,
                 "reranker_gpu_layers_requested"),
            )

        for model_key, setting_key, default_name, loader, gpu_setting in specifications:
            with self._startup_models_lock:
                self.startup_model_status[model_key] = {
                    "status": "loading", "message": f"Loading {default_name}…"
                }
            path = self._resolve_startup_model_path(setting_key, default_name)
            if path is None:
                with self._startup_models_lock:
                    self.startup_model_status[model_key] = {
                        "status": "not_found",
                        "message": (
                            f"{default_name} was not found in {KNOWLEDGE_MODELS_DIR}. "
                            "Select it in Knowledge > Browse."
                        ),
                    }
                continue
            saved_settings = self.store.settings()
            legacy_gpu_setting = gpu_setting.replace("_requested", "")
            gpu_layers = self.store._parse_setting(
                saved_settings.get(gpu_setting, saved_settings.get(legacy_gpu_setting)), -1
            )
            effective_gpu_layers = int(gpu_layers if gpu_layers is not None else -1)
            try:
                loader(path, effective_gpu_layers)
                with self._startup_models_lock:
                    device = "CPU" if effective_gpu_layers == 0 else "GPU"
                    self.startup_model_status[model_key] = {
                        "status": "loaded",
                        "message": f"Loaded {Path(path).name} · {device}",
                    }
            except Exception as exc:
                with self._startup_models_lock:
                    self.startup_model_status[model_key] = {
                        "status": "failed", "message": f"Could not load {Path(path).name}: {type(exc).__name__}: {exc}",
                    }
        return {key: dict(value) for key, value in self.startup_model_status.items()}


    def model_status(self) -> dict[str, Any]:
        settings = self.store.settings()
        vector_settings = self._vector_settings() if getattr(self, "registry_enabled", False) else settings
        embedder_record = (
            self.store.get_embedder(self.embedder_identity)
            if getattr(self, "registry_enabled", False) and self.embedder_identity else None
        )
        return {
            "embedder_loaded": self.embedder is not None,
            "embedder_id": self.embedder_identity,
            "embedder_name_metadata": (embedder_record or {}).get("model_name"),
            "pending_embedder_id": getattr(self, "pending_embedder_id", None),
            "active_embedder_id": getattr(self, "active_embedder_id", None),
            "active_library_id": getattr(self, "active_library_id", None),
            "embedders": self.store.list_embedders() if getattr(self, "registry_enabled", False) else [],
            "embedder_path": self.embedder_path or self.store._parse_setting(settings.get("embedder_path")),
            "embedder_name": (
                (embedder_record or {}).get("model_name")
                or (Path(self.embedder_path).name if self.embedder_path else None)
                if getattr(self, "registry_enabled", False)
                else (Path(self.embedder_path).name if self.embedder_path else DEFAULT_EMBEDDER_NAME)
            ),
            "reranker_loaded": self.reranker is not None,
            "reranker_path": self.reranker_path or self.store._parse_setting(settings.get("reranker_path")),
            "reranker_name": Path(self.reranker_path).name if self.reranker_path else DEFAULT_RERANKER_NAME,
            "embedding_dimension": (self.embedder_dimension if getattr(self, "registry_enabled", False)
                                    else self.store._parse_setting(settings.get("embedding_dimension"))),
            "embedder_gpu_layers": self.embedder_gpu_layers if self.embedder is not None else self.store._parse_setting(settings.get("embedder_gpu_layers"), -1),
            "embedder_device": ("CPU" if self.embedder_gpu_layers == 0 else "GPU") if self.embedder is not None else None,
            "embedder_requested_gpu_layers": self.embedder_requested_gpu_layers if self.embedder is not None else self.store._parse_setting(settings.get("embedder_gpu_layers_requested", settings.get("embedder_gpu_layers")), -1),
            "embedder_threads": max(1, os.cpu_count() or 8),
            "reranker_gpu_layers": self.reranker_gpu_layers if self.reranker is not None else self.store._parse_setting(settings.get("reranker_gpu_layers"), -1),
            "reranker_device": ("CPU" if self.reranker_gpu_layers == 0 else "GPU") if self.reranker is not None else None,
            "reranker_requested_gpu_layers": self.reranker_requested_gpu_layers if self.reranker is not None else self.store._parse_setting(settings.get("reranker_gpu_layers_requested", settings.get("reranker_gpu_layers")), -1),
            "ann_index_type": self.store._parse_setting(vector_settings.get("ann_index_type")),
            "ann_indexed_row_count": self.store._parse_setting(vector_settings.get("ann_indexed_row_count"), 0),
            "ann_index_updated_at": self.store._parse_setting(vector_settings.get("ann_index_updated_at")),
            "chunk_size": self.store._parse_setting(settings.get("chunk_size"), DEFAULT_CHUNK_SIZE),
            "chunk_overlap": self.store._parse_setting(settings.get("chunk_overlap"), DEFAULT_OVERLAP),
            "storage_path": str(self.store.path.parent),
            "vector_database_path": str(self.vector_path),
            "startup_model_status": {key: dict(value) for key, value in self.startup_model_status.items()},
        }

