"""Embedding model and independent reranker lifecycle operations."""

from __future__ import annotations

import gc
import logging
import os
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Callable

from .gpu_lifecycle import GPU_LIFECYCLE_LOCK
from .knowledge_common import (
    DEFAULT_CHUNK_SIZE, DEFAULT_EMBEDDER_NAME, DEFAULT_OVERLAP,
    DEFAULT_RERANKER_CONTEXT, DEFAULT_RERANKER_NAME, _normalise_vector,
)
from .embedder_registry import (
    DEFAULT_EMBEDDING_CONFIG, knowledge_model_display_name, normalize_embedding_config,
)
from .operations import OperationCancelledError
from .model_paths import KNOWLEDGE_MODELS_DIR, find_model_file
from .model_fingerprint import get_model_fingerprint
from .model_load_profiles import (
    build_embedder_load_options,
    build_reranker_load_options,
)


class EmbedderNativeLoadError(RuntimeError):
    """The native llama.cpp embedding constructor failed after validation."""


class KnowledgeModelMixin:
    """Mixin for model operations."""

    def _knowledge_model_display_name(self, model_path: str | Path) -> str:
        """Return a cached GGUF metadata name, falling back to the file stem."""
        path = Path(model_path).expanduser().resolve()
        cache = getattr(self, "_knowledge_model_name_cache", None)
        if cache is None:
            cache = {}
            self._knowledge_model_name_cache = cache
        cache_key = str(path)
        cached = cache.get(cache_key)
        if cached:
            return cached

        metadata_name = None
        if path.is_file():
            try:
                from .model.gguf_inspector import inspect_gguf_header_metadata

                metadata_name = inspect_gguf_header_metadata(path).get("model_name_metadata")
            except Exception:
                # Display naming must not mask the model loader's more useful
                # validation error. An unavailable name falls back to filename.
                metadata_name = None

        display_name = knowledge_model_display_name(metadata_name, path)
        cache[cache_key] = display_name
        return display_name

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
            kwargs = {"pooling_type": pooling, "n_ctx": DEFAULT_RERANKER_CONTEXT}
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
            # Snippets are capped at 5,000 characters, so a 2,048-token
            # context comfortably covers the default embedding input while
            # reducing VRAM use. Keep this fixed for older registrations too.
            kwargs = {"pooling_type": pooling, "n_ctx": 2048, "n_seq_max": 1}
        # GPU placement remains independent from vector identity. Pooling is
        # retained from the embedder registration; runtime memory settings are fixed.
        load_options = (
            build_reranker_load_options(llama_cpp)
            if reranker else build_embedder_load_options(llama_cpp)
        )
        kwargs.update({
            "model_path": str(model_path), "n_gpu_layers": int(n_gpu_layers),
            "n_batch": 2048,
            "n_ubatch": 2048,
            "n_threads": max(1, os.cpu_count() or 8),
            **load_options,
            "verbose": False, "embeddings": True,
        })
        # Keep embedder and reranker runtime contexts independent of the chat model.
        return LlamaEmbedding(**kwargs)


    @staticmethod
    def _model_identity(path: str) -> str:
        """Return a filename fallback when no loaded fingerprint is available.

        Normal model loads set ``embedder_identity`` to the file-size + prefix
        fingerprint identity. This fallback is for test fixtures that publish an
        embedder without passing through the model loader.
        """
        return Path(path).expanduser().name.casefold()


    @staticmethod
    def _close_native_model(model: Any) -> None:
        """Call an explicit native close hook when the wrapper exposes one.

        Some llama-cpp-python embedding wrappers release their native context
        from ``__del__`` rather than a public ``close`` method. Callers must
        therefore also drop every strong Python reference and collect cycles
        before constructing a replacement model.
        """
        close = getattr(model, "close", None)
        if callable(close):
            close()

    def _release_active_embedder(
        self, *, operation_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Detach and fully release the active native embedder before a replacement.

        The native context can keep GPU memory allocated until the wrapper is
        finalized. Merely calling ``close`` and keeping the old wrapper in a
        local variable is insufficient for wrappers whose cleanup happens in
        ``__del__``. This method removes all service references, calls explicit
        cleanup when available, drops its final local reference, and collects
        cycles before returning. If explicit close fails, the exception is
        propagated and a replacement constructor must not run.
        """
        previous_model = self.embedder
        self.embedder = None
        self.embedder_path = None
        self.embedder_identity = None
        self.embedder_dimension = None
        self.embedder_gpu_layers = None
        self.embedder_requested_gpu_layers = None

        if previous_model is None:
            return False

        if callable(operation_progress):
            operation_progress({"stage": "closing_previous_model"})

        close_error: str | None = None
        try:
            self._close_native_model(previous_model)
        except Exception as exc:
            # Do not keep the close exception's traceback alive: its frame
            # contains the bound native wrapper and would prevent __del__ from
            # releasing the llama.cpp context before this function exits.
            close_error = f"{type(exc).__name__}: {exc}"
            exc.__traceback__ = None
        finally:
            # Some wrappers own the llama.cpp context until their Python
            # destructor runs. Do not retain ``previous_model`` while a new
            # native constructor reserves VRAM.
            previous_model = None
            gc.collect()

        if close_error is not None:
            raise RuntimeError(
                f"Could not close the previous embedder; replacement loading was stopped: {close_error}"
            )

        if callable(operation_progress):
            operation_progress({"stage": "previous_model_released"})
        return True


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
        resolved_model_path = Path(path).expanduser().resolve(strict=True)
        actual_fingerprint = get_model_fingerprint(
            resolved_model_path, cancel_check=operation_check,
        )
        if getattr(self, "registry_enabled", False):
            if registered_embedder_id:
                registration = self.store.get_embedder(registered_embedder_id)
                if registration is None:
                    raise KeyError("Registered embedder was not found during model activation.")
                if resolved_model_path != Path(registration["model_path"]).expanduser().resolve():
                    raise ValueError("The requested model path does not match the registered embedder.")
                registered_fingerprint = str(registration.get("file_fingerprint") or "").casefold()
                registered_size = int(registration.get("file_size") or 0)
                if not registered_fingerprint:
                    # Upgrade a pre-fingerprint registration in place. Keep its
                    # ID and database name so existing libraries and vectors remain paired.
                    registration = self.store.update_embedder_file_identity(
                        registered_embedder_id,
                        actual_fingerprint.prefix_sha256,
                        actual_fingerprint.file_size,
                    ) or registration
                    registered_fingerprint = actual_fingerprint.prefix_sha256
                    registered_size = actual_fingerprint.file_size
                if (
                    registered_fingerprint != actual_fingerprint.prefix_sha256
                    or registered_size != actual_fingerprint.file_size
                ):
                    raise ValueError(
                        "The embedder file fingerprint or size has changed since this library was registered. "
                        "Register the current GGUF and create a new library to avoid mixing vectors "
                        "from different model files."
                    )
            else:
                registration = self.register_embedder(
                    path, embedding_config, operation_check=operation_check,
                    operation_progress=operation_progress,
                )
            identity = str(registration["id"])
            embedding_config = dict(registration.get("config") or DEFAULT_EMBEDDING_CONFIG)
        else:
            # Keep even the non-registry index path tied to the same lightweight
            # model identity used by the embedder registry.
            identity = actual_fingerprint.identity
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
                                   else self._knowledge_model_display_name(resolved_path)),
                    "embedder_id": identity if getattr(self, "registry_enabled", False) else None,
                    "model_path": resolved_path, "gpu_layers": effective,
                    "requested_gpu_layers": requested,
                    "device": "CPU" if effective == 0 else "GPU",
                    "cpu_threads": max(1, os.cpu_count() or 8),
                }

            # Release the previous native context completely before the next
            # LlamaEmbedding constructor can reserve GPU memory. The old model
            # is detached, explicitly closed when supported, dereferenced and
            # garbage-collected inside this helper; no local alias survives.
            self._release_active_embedder(operation_progress=operation_progress)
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
                           else self._knowledge_model_display_name(resolved_path)),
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

    def ensure_reranker_loaded(self) -> bool:
        """Lazily restore the remembered reranker when retrieval needs it.

        Unload Models clears native resources but leaves reranker_path and its
        placement settings in the Knowledge store. A later retrieval loads the
        same model without requiring the user to revisit Knowledge settings.
        """
        if self.reranker is not None:
            return True
        settings = self.store.settings()
        path = self._resolve_startup_model_path("reranker_path", DEFAULT_RERANKER_NAME)
        if path is None:
            return False
        legacy_gpu_setting = "reranker_gpu_layers"
        requested = self.store._parse_setting(
            settings.get("reranker_gpu_layers_requested", settings.get(legacy_gpu_setting)), -1
        )
        effective = self.store._parse_setting(settings.get(legacy_gpu_setting), requested)
        self.load_reranker(
            str(path), int(effective if effective is not None else -1),
            requested_gpu_layers=int(requested if requested is not None else -1),
        )
        return self.reranker is not None


    def load_reranker(
        self, path: str, n_gpu_layers: int = -1, *,
        requested_gpu_layers: int | None = None,
        operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> dict[str, Any]:
        """Load exactly one independent reranker with cooperative cancellation."""
        self._check_operation(operation_check)
        resolved_path = str(Path(path).expanduser().resolve(strict=True))
        # Verify built-in defaults against their trusted hashes. Custom rerankers
        # are accepted on first load and cached by the shared model-hash cache.
        reranker_fingerprint = get_model_fingerprint(
            resolved_path, cancel_check=operation_check,
        )
        effective = int(n_gpu_layers)
        requested = int(effective if requested_gpu_layers is None else requested_gpu_layers)
        with GPU_LIFECYCLE_LOCK, self.index_lock, self.reranker_lock:
            self._check_operation(operation_check)
            if (
                self.reranker is not None
                and self.reranker_path == resolved_path
                and getattr(self, "reranker_identity", None) == reranker_fingerprint.identity
                and self.reranker_gpu_layers == effective
            ):
                return {
                    "loaded": True, "already_loaded": True,
                    "model_name": self.reranker_name or self._knowledge_model_display_name(resolved_path),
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
            self.reranker_name = None
            self.reranker_identity = None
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
                self.reranker_name = self._knowledge_model_display_name(resolved_path)
                self.reranker_identity = reranker_fingerprint.identity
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
            "model_name": self.reranker_name or self._knowledge_model_display_name(resolved_path),
            "model_path": resolved_path,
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
                    # Detach service references only after an explicit close
                    # succeeds. Then drop the final local reference and collect
                    # cycles before the next native model is unloaded/loaded.
                    self._close_native_model(model)
                self.reranker = None
                self.reranker_path = None
                self.reranker_name = None
                self.reranker_identity = None
                self.reranker_gpu_layers = None
                self.reranker_requested_gpu_layers = None
                model = None
                gc.collect()

            self._commit_operation(operation_commit, unload)


    def unload_embedder(
        self, *, operation_check: Callable[[], None] | None = None,
        operation_commit: Callable[[Callable[[], None]], bool] | None = None,
    ) -> None:
        """Unload the active embedder at a non-cancellable cleanup boundary."""
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock, self.embedder_lock:
            self._check_operation(operation_check)

            def unload() -> None:
                self._release_active_embedder()

            self._commit_operation(operation_commit, unload)


    def close(self) -> None:
        """Stop ingestion, then attempt every independent Knowledge cleanup.

        A failed cleanup operation must not prevent the remaining resources
        from being released. The ingestion worker is the exception: model and
        vector-store resources must remain alive until that worker has fully
        terminated because it may still be executing native embedding or
        LanceDB operations.
        """
        import threading

        cleanup_errors: list[str] = []

        # Close the enqueue race first. Setting the flag while holding the job
        # lock prevents a request from starting a new worker while shutdown is
        # beginning. Release the lock before joining: the worker needs it to
        # persist its final job state.
        jobs_lock = getattr(self, "_jobs_lock", None)
        if jobs_lock is not None:
            with jobs_lock:
                self._ingestion_shutdown = True
                worker = getattr(self, "_ingestion_worker_thread", None)
        else:
            worker = getattr(self, "_ingestion_worker_thread", None)

        shutdown_ingestion = getattr(self, "shutdown_ingestion", None)
        if callable(shutdown_ingestion):
            try:
                shutdown_ingestion()
            except Exception as exc:
                cleanup_errors.append(
                    f"ingestion shutdown: {type(exc).__name__}: {exc}"
                )

        # shutdown_ingestion normally enqueues a sentinel and performs a
        # bounded join. If it failed partway through, make a best-effort
        # fallback to wake the worker. Pending jobs will observe the shutdown
        # flag and be cancelled instead of being started.
        worker = getattr(self, "_ingestion_worker_thread", None) or worker
        if worker is not None and worker is not threading.current_thread():
            try:
                if worker.is_alive():
                    for cancel_event in getattr(self, "_job_cancel_events", {}).values():
                        cancel_event.set()
                    if not getattr(self, "_ingestion_sentinel_enqueued", False):
                        ingestion_queue = getattr(self, "_ingestion_queue", None)
                        if ingestion_queue is not None:
                            ingestion_queue.put(None)
                            self._ingestion_sentinel_enqueued = True
                # The normal shutdown wait is intentionally bounded so callers
                # can report progress. Final close is not: unloading native
                # models or the vector DB while this worker is alive is unsafe.
                worker.join()
                if worker.is_alive():
                    cleanup_errors.append(
                        "ingestion worker is still running; Knowledge models and vector database were not unloaded"
                    )
            except Exception as exc:
                cleanup_errors.append(
                    f"ingestion worker join: {type(exc).__name__}: {exc}"
                )
        elif worker is threading.current_thread():
            cleanup_errors.append(
                "Knowledge shutdown was requested from the ingestion worker; resources were not unloaded"
            )

        worker_stopped = worker is None or worker is not threading.current_thread()
        if worker is not None and worker is not threading.current_thread():
            try:
                worker_stopped = not worker.is_alive()
            except Exception as exc:
                worker_stopped = False
                cleanup_errors.append(
                    f"ingestion worker status: {type(exc).__name__}: {exc}"
                )
        if not worker_stopped:
            # This is a hard safety boundary. Do not acquire model/vector locks
            # or destroy resources still potentially in use by the worker.
            detail = "; ".join(cleanup_errors) or "worker did not terminate"
            raise RuntimeError(f"Knowledge shutdown was incomplete: {detail}")

        # Keep the same lock order as activation/model switching. Each cleanup
        # step is isolated so one native close failure cannot skip the others.
        with self.library_switch_lock, GPU_LIFECYCLE_LOCK, self.index_lock:
            for label, unload in (
                ("reranker", self.unload_reranker),
                ("embedder", self.unload_embedder),
            ):
                try:
                    unload()
                except Exception as exc:
                    cleanup_errors.append(
                        f"{label} unload: {type(exc).__name__}: {exc}"
                    )

            try:
                with self._vector_db_lock:
                    connection, self._vector_db_connection = self._vector_db_connection, None
                    self._chunks_table = None
                close = getattr(connection, "close", None)
                if callable(close):
                    close()
            except Exception as exc:
                cleanup_errors.append(
                    f"vector database close: {type(exc).__name__}: {exc}"
                )

        if cleanup_errors:
            raise RuntimeError(
                "Knowledge shutdown was incomplete: " + "; ".join(cleanup_errors)
            )


    def _resolve_startup_model_path(self, setting_key: str, default_name: str) -> str | None:
        """Resolve default Knowledge models from the canonical folder by filename.

        The built-in reranker is never loaded from an old source/project path.
        Embedder registry activation resolves its registered filename separately.
        """
        saved = self.store._parse_setting(self.store.settings().get(setting_key))

        if setting_key == "reranker_path":
            is_default = (
                not isinstance(saved, str)
                or not saved.strip()
                or Path(saved).expanduser().name.casefold() == default_name.casefold()
            )
            if is_default:
                found = find_model_file(KNOWLEDGE_MODELS_DIR, default_name)
                setting_path = (
                    str(found) if found is not None
                    else str((KNOWLEDGE_MODELS_DIR / default_name).expanduser().resolve())
                )
                if saved != setting_path:
                    try:
                        self.store.set_setting(setting_key, setting_path)
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "Could not update the saved default reranker path to %s.",
                            setting_path, exc_info=True,
                        )
                return str(found) if found is not None else None

            # A user-selected non-default reranker remains supported.
            if isinstance(saved, str) and saved.strip():
                candidate = Path(saved).expanduser()
                try:
                    if candidate.is_file():
                        return str(candidate.resolve())
                except OSError:
                    pass
            default_path = find_model_file(KNOWLEDGE_MODELS_DIR, default_name)
            if default_path is not None:
                setting_path = str(default_path)
                if saved != setting_path:
                    try:
                        self.store.set_setting(setting_key, setting_path)
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "Could not update the saved default reranker path to %s.",
                            setting_path, exc_info=True,
                        )
                return setting_path
            return None

        # Preserve a valid explicitly selected non-registry model path. The
        # canonical per-user location is the default fallback, not an override
        # for a model the user deliberately selected.
        candidates: list[Path] = []
        # Preserve only an explicitly selected absolute custom model path.
        # Relative project/CWD paths are not searched in InvenLens.
        if isinstance(saved, str) and saved.strip():
            saved_path = Path(saved).expanduser()
            if saved_path.is_absolute():
                candidates.append(saved_path)
        canonical = find_model_file(KNOWLEDGE_MODELS_DIR, default_name)
        if canonical is not None:
            candidates.append(canonical)
        for candidate in candidates:
            try:
                if candidate.is_file():
                    return str(candidate.resolve())
            except OSError:
                continue
        return None


    def _auto_activate_default_embedder(self) -> dict[str, Any] | None:
        """Register and activate the default BGE-M3 when its named file exists."""
        path = find_model_file(KNOWLEDGE_MODELS_DIR, DEFAULT_EMBEDDER_NAME)
        if path is None:
            return None

        registration = self.register_embedder(str(path))
        embedder_id = str(registration["id"])
        library = self.store.default_library_for_embedder(embedder_id)
        if library is None:
            # Prefer the untouched built-in placeholder on a fresh install;
            # otherwise claim the first genuinely empty, unassigned library.
            libraries = self.store.list_libraries()

            def is_empty_unassigned(item: dict[str, Any]) -> bool:
                return (
                    not item.get("embedder_id")
                    and int(item.get("document_count") or 0) == 0
                    and int(item.get("topic_count") or 0) == 0
                )

            empty_library = next(
                (item for item in libraries if item.get("id") == "default" and is_empty_unassigned(item)),
                None,
            )
            if empty_library is None:
                empty_library = next(
                    (item for item in libraries if is_empty_unassigned(item)), None
                )
            if empty_library is not None:
                library = self.store.assign_library_embedder(
                    str(empty_library["id"]), embedder_id
                )
            else:
                library = self.store.create_library("Default Library", embedder_id)

        result = self.activate_library(str(library["id"]))
        with self._startup_models_lock:
            self.startup_model_status["embedder"] = {
                "status": "loaded",
                "message": (
                    f"Loaded {result.get('embedder_name') or path.name} "
                    f"for {result.get('library_name') or library['name']}"
                ),
            }
        return result


    def restore_saved_models_on_startup(self) -> dict[str, dict[str, Any]]:
        """Restore the selected embedder, auto-create BGE-M3's first library, and load reranker."""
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
                    selected_library = self.store.get_library(str(active_library_id))
                    selected_embedder_id = (
                        str(selected_library.get("embedder_id") or "")
                        if selected_library else ""
                    )
                    registered_embedder = (
                        self.store.get_embedder(selected_embedder_id)
                        if selected_embedder_id else None
                    )
                    if not selected_library or not registered_embedder:
                        # Older installs could persist the placeholder "default"
                        # library as active even though it has no embedder. Treat
                        # that as an empty selection and initialize BGE-M3 when
                        # the default GGUF is present.
                        result = self._auto_activate_default_embedder()
                        if result is None:
                            with self._startup_models_lock:
                                self.startup_model_status["embedder"] = {
                                    "status": "not_found",
                                    "message": (
                                        f"{DEFAULT_EMBEDDER_NAME} was not found in {KNOWLEDGE_MODELS_DIR}. "
                                        "Place it there or select an embedder in Knowledge."
                                    ),
                                }
                        else:
                            with self._startup_models_lock:
                                self.startup_model_status["embedder"] = {
                                    "status": "loaded",
                                    "message": (
                                        f"Loaded {result.get('embedder_name', DEFAULT_EMBEDDER_NAME)} "
                                        f"for {result.get('library_name', 'Default Library')}"
                                    ),
                                }
                    else:
                        registered_path = Path(str(registered_embedder.get("model_path") or "")).expanduser()
                        if registered_path.name.casefold() == DEFAULT_EMBEDDER_NAME.casefold():
                            canonical_default = find_model_file(KNOWLEDGE_MODELS_DIR, DEFAULT_EMBEDDER_NAME)
                            if canonical_default is not None:
                                registered_path = canonical_default
                        if not registered_path.is_file():
                            raise FileNotFoundError(
                                f"Registered embedder file is missing: {registered_path.name}. "
                                "Place it in the default embedder folder or select it in Knowledge > Browse."
                            )
                        current_fingerprint = get_model_fingerprint(registered_path)
                        registered_fingerprint = str(
                            registered_embedder.get("file_fingerprint") or ""
                        ).casefold()
                        registered_size = int(registered_embedder.get("file_size") or 0)
                        if not registered_fingerprint:
                            # Upgrade old registrations in place while preserving
                            # their ID, library assignments and vector database.
                            registered_embedder = self.store.update_embedder_file_identity(
                                str(registered_embedder["id"]),
                                current_fingerprint.prefix_sha256,
                                current_fingerprint.file_size,
                            ) or registered_embedder
                            registered_fingerprint = current_fingerprint.prefix_sha256
                            registered_size = current_fingerprint.file_size
                        if (
                            registered_fingerprint != current_fingerprint.prefix_sha256
                            or registered_size != current_fingerprint.file_size
                        ):
                            if registered_path.name.casefold() == DEFAULT_EMBEDDER_NAME.casefold():
                                # A changed default gets a new identity and library;
                                # existing vectors remain associated with the old model.
                                result = self._auto_activate_default_embedder()
                                if result is None:
                                    raise FileNotFoundError(
                                        f"{DEFAULT_EMBEDDER_NAME} was not found in {KNOWLEDGE_MODELS_DIR}."
                                    )
                            else:
                                raise RuntimeError(
                                    f"Embedder file fingerprint changed for '{registered_path.name}'. "
                                    "The existing library remains associated with the previous model. "
                                    "Register this model again and create a new library."
                                )
                        else:
                            result = self.activate_library(str(active_library_id))
                        with self._startup_models_lock:
                            self.startup_model_status["embedder"] = {
                                "status": "loaded",
                                "message": f"Loaded {result['embedder_name']} for {result['library_name']}",
                            }
                except FileNotFoundError as exc:
                    try:
                        fallback = self._auto_activate_default_embedder()
                    except Exception as fallback_exc:
                        fallback = None
                        exc = fallback_exc
                    if fallback is None:
                        with self._startup_models_lock:
                            self.startup_model_status["embedder"] = {
                                "status": "not_found", "message": str(exc)
                            }
                except Exception as exc:
                    with self._startup_models_lock:
                        self.startup_model_status["embedder"] = {
                            "status": "failed", "message": f"{type(exc).__name__}: {exc}"
                        }
            else:
                try:
                    result = self._auto_activate_default_embedder()
                    if result is None:
                        with self._startup_models_lock:
                            self.startup_model_status["embedder"] = {
                                "status": "not_found",
                                "message": (
                                    f"{DEFAULT_EMBEDDER_NAME} was not found in {KNOWLEDGE_MODELS_DIR}. "
                                    "Place it there or select it in Knowledge > Browse."
                                ),
                            }
                    else:
                        self.active_embedder_id = str(result.get("embedder_id") or self.active_embedder_id or "") or None
                        self.active_library_id = str(result.get("library_id") or self.active_library_id or "") or None
                except Exception as exc:
                    with self._startup_models_lock:
                        self.startup_model_status["embedder"] = {
                            "status": "failed", "message": f"{type(exc).__name__}: {exc}"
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
                            "Place it there or select it in Knowledge > Browse."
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
        embedder_path = self.embedder_path or self.store._parse_setting(settings.get("embedder_path"))
        reranker_path = self.reranker_path or self.store._parse_setting(settings.get("reranker_path"))
        if not self.reranker_path and (
            not reranker_path
            or Path(str(reranker_path)).expanduser().name.casefold() == DEFAULT_RERANKER_NAME.casefold()
        ):
            # Expose the stable absolute default even before the GGUF is present.
            reranker_path = str((KNOWLEDGE_MODELS_DIR / DEFAULT_RERANKER_NAME).resolve())
        embedder_name = (embedder_record or {}).get("model_name")
        if not embedder_name and embedder_path:
            embedder_name = self._knowledge_model_display_name(embedder_path)
        elif not embedder_name and not getattr(self, "registry_enabled", False):
            embedder_name = DEFAULT_EMBEDDER_NAME
        reranker_name = self.reranker_name
        if not reranker_name and reranker_path:
            reranker_name = self._knowledge_model_display_name(reranker_path)
        if not reranker_name:
            reranker_name = DEFAULT_RERANKER_NAME

        return {
            "embedder_loaded": self.embedder is not None,
            "embedder_id": self.embedder_identity,
            "embedder_name_metadata": (embedder_record or {}).get("model_name"),
            "pending_embedder_id": getattr(self, "pending_embedder_id", None),
            "active_embedder_id": getattr(self, "active_embedder_id", None),
            "active_library_id": getattr(self, "active_library_id", None),
            "embedders": self.store.list_embedders() if getattr(self, "registry_enabled", False) else [],
            "embedder_path": embedder_path,
            "embedder_name": embedder_name,
            "reranker_loaded": self.reranker is not None,
            "reranker_path": reranker_path,
            "reranker_name": reranker_name,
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

