"""The persistent ingestion queue consumer."""

from __future__ import annotations
import logging
import queue
import threading

class IngestionWorkersMixin:
    """The persistent ingestion queue consumer."""

    def _set_ingestion_operation_phase(
        self, job_id: str, phase: str, message: str = ""
    ) -> None:
        """Mirror meaningful ingestion stages into the shared operation registry."""
        with self._jobs_lock:
            context = self._job_operation_contexts.get(str(job_id))
        if context is None:
            return
        registry, operation_id = context
        try:
            registry.set_phase(operation_id, phase, message=message)
        except Exception:
            logging.getLogger(__name__).exception(
                "Could not update operation status for ingestion job %s.", job_id
            )

    def _finish_ingestion_operation(self, job_id: str) -> None:
        """Finalize operation ownership only after the queue worker has settled."""
        with self._jobs_lock:
            context = self._job_operation_contexts.pop(str(job_id), None)
        if context is None:
            return
        registry, operation_id = context
        job = self.store.get_job(str(job_id)) or {}
        status = str(job.get("status") or "")
        if status == "failed":
            outcome = "failed"
            terminal_phase = "failed"
        elif status == "cancelled":
            outcome = "completed"
            terminal_phase = "cancelled"
        else:
            # OperationRegistry checks the bound worker event, so a Stop that
            # arrived after the durable job update still resolves as cancelled.
            outcome = "completed"
            terminal_phase = "completed"
        message = str(job.get("message") or f"Ingestion job finished with status {status or 'unknown'}.")
        try:
            registry.set_phase(operation_id, terminal_phase, message=message)
        except Exception:
            logging.getLogger(__name__).exception(
                "Could not set terminal phase for ingestion job %s.", job_id
            )
        try:
            registry.finish(operation_id, outcome=outcome, message=message)
        except Exception:
            logging.getLogger(__name__).exception(
                "Could not finalize operation for ingestion job %s.", job_id
            )

    def _ensure_ingestion_worker_locked(self) -> None:
        """Start one persistent queue consumer unless shutdown has begun."""
        if self._ingestion_shutdown:
            return
        worker = self._ingestion_worker_thread
        if worker is not None and worker.is_alive():
            return
        worker = threading.Thread(
            target=self._ingestion_worker_loop,
            name="knowledge-ingestion-queue", daemon=True,
        )
        self._ingestion_worker_thread = worker
        worker.start()

    def _ingestion_worker_loop(self) -> None:
        """Consume ingestion jobs serially until the shutdown sentinel arrives."""
        while True:
            try:
                queued_job = self._ingestion_queue.get(timeout=0.5)
            except queue.Empty:
                with self._jobs_lock:
                    if self._ingestion_queue.empty():
                        self._ingestion_worker_thread = None
                        return
                continue
            if queued_job is None:
                self._ingestion_queue.task_done()
                with self._jobs_lock:
                    self._ingestion_worker_thread = None
                return

            job_id = str(queued_job[0])
            should_run = False
            with self._jobs_lock:
                current = self.store.get_job(job_id)
                cancel_event = queued_job[5]
                should_run = bool(
                    not self._ingestion_shutdown
                    and current is not None
                    and current.get("status") == "queued"
                    and not cancel_event.is_set()
                )
                if should_run:
                    self._set_ingestion_operation_phase(
                        job_id, "ingestion_running", "Ingestion worker started."
                    )
                    self._active_ingestion_job_id = job_id
                elif current is not None and current.get("status") == "queued":
                    self.store.update_job(
                        job_id, status="cancelled", phase="cancelled",
                        message="Ingestion cancelled before processing started.",
                    )
            try:
                if should_run:
                    try:
                        self._run_ingestion(*queued_job)
                    except Exception as exc:
                        logging.exception("Unhandled ingestion worker failure for job %s", job_id)
                        try:
                            cancelled = bool(queued_job[5].is_set())
                            self.store.update_job(
                                job_id,
                                status="cancelled" if cancelled else "failed",
                                phase="cancelled" if cancelled else "failed",
                                message=(
                                    "Ingestion cancelled while the worker was stopping."
                                    if cancelled else f"{type(exc).__name__}: {exc}"
                                ),
                            )
                        except Exception:
                            logging.exception("Could not persist failure state for ingestion job %s", job_id)
            finally:
                # A worker implementation may return after observing the event
                # without explicitly writing a terminal state. Never leave a
                # shutdown-cancelled job stuck in "cancelling".
                try:
                    current = self.store.get_job(job_id)
                    if queued_job[5].is_set() and current and current.get("status") in {
                        "running", "cancelling",
                    }:
                        self.store.update_job(
                            job_id, status="cancelled", phase="cancelled",
                            message="Ingestion cancelled during worker shutdown.",
                        )
                except Exception:
                    logging.exception("Could not finalize ingestion state for job %s", job_id)
                with self._jobs_lock:
                    self._job_cancel_events.pop(job_id, None)
                    if self._active_ingestion_job_id == job_id:
                        self._active_ingestion_job_id = None
                self._finish_ingestion_operation(job_id)
                self._ingestion_queue.task_done()
