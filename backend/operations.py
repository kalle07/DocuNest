"""Thread-safe, application-scoped cancellation state for long-running work."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import threading
import uuid
from typing import Any, Callable, Literal


OperationStatus = Literal[
    "starting", "running", "cancelling", "completed", "cancelled", "failed"
]
_TERMINAL_STATUSES = frozenset({"completed", "cancelled", "failed"})
_ACTIVE_STATUSES = frozenset({"starting", "running", "cancelling"})


class OperationNotFoundError(KeyError):
    """Raised when an operation ID is not present in the registry."""


class OperationNotActiveError(RuntimeError):
    """Raised when a caller tries to attach work to a terminal operation."""


class OperationCancelledError(RuntimeError):
    """Raised by cooperative work when its operation has been cancelled."""


def _utc_now() -> str:
    """Return a timezone-aware ISO timestamp."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class OperationRecord:
    """Mutable server-side operation state and its cooperative cancellation event."""

    operation_id: str
    kind: str
    scope: str | None = None
    status: OperationStatus = "starting"
    message: str = ""
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    finished_at: str | None = None
    cancel_requested: bool = False
    cancellable: bool = True
    phase: str = "starting"
    progress: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    event_sequence: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    worker_cancel_event: threading.Event | None = field(default=None, repr=False)

    @property
    def terminal(self) -> bool:
        """Whether the operation has reached a final state."""
        return self.status in _TERMINAL_STATUSES

    def snapshot(
        self, *, after_event_sequence: int = 0, include_events: bool = True,
    ) -> dict[str, Any]:
        """Return a JSON-safe view without exposing synchronization primitives."""
        return {
            "operation_id": self.operation_id,
            "kind": self.kind,
            "scope": self.scope,
            "status": self.status,
            "message": self.message,
            "cancel_requested": self.cancel_requested or self.cancel_event.is_set(),
            "cancellable": self.cancellable,
            "phase": self.phase,
            "progress": dict(self.progress) if self.progress is not None else None,
            "events": ([dict(event) for event in self.events
                        if int(event.get("sequence", 0)) > max(0, int(after_event_sequence))]
                       if include_events else []),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }


class OperationRegistry:
    """Own operation IDs, lifecycle state, and per-operation cancel events.

    Each application receives one registry. Independent operations never share
    cancellation events, so stopping one operation cannot signal another.
    Terminal records are retained in a bounded history for status inspection.
    """

    def __init__(self, *, history_limit: int = 128) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be at least one")
        self._lock = threading.RLock()
        self._operations: OrderedDict[str, OperationRecord] = OrderedDict()
        self._history_limit = history_limit

    def start(self, kind: str, *, scope: str | None = None) -> OperationRecord:
        """Register a new operation in the starting state."""
        normalized_kind = str(kind).strip()
        if not normalized_kind:
            raise ValueError("Operation kind cannot be empty.")
        operation = OperationRecord(
            operation_id=uuid.uuid4().hex,
            kind=normalized_kind,
            scope=str(scope).strip() if scope else None,
        )
        with self._lock:
            self._operations[operation.operation_id] = operation
            self._prune_history_locked()
        return operation

    def get(self, operation_id: str) -> OperationRecord:
        """Return the mutable operation record for a known ID."""
        with self._lock:
            operation = self._operations.get(str(operation_id))
            if operation is None:
                raise OperationNotFoundError(operation_id)
            return operation

    def snapshot(
        self, operation_id: str, *, after_event_sequence: int = 0
    ) -> dict[str, Any]:
        """Return state and only events newer than the caller's sequence cursor."""
        with self._lock:
            return self._get_locked(operation_id).snapshot(
                after_event_sequence=after_event_sequence,
            )

    @staticmethod
    def _cancellation_was_requested(operation: OperationRecord) -> bool:
        """Check both the operation event and any worker-owned abort event."""
        worker_event = operation.worker_cancel_event
        return bool(
            operation.cancel_requested
            or operation.cancel_event.is_set()
            or (worker_event is not None and worker_event.is_set())
        )

    def bind_cancel_event(
        self, operation_id: str, cancel_event: threading.Event
    ) -> OperationRecord:
        """Bind an operation to a worker-owned event without losing an earlier Stop.

        Some native runtimes expose one persistent abort callback/event. Binding
        that event lets the operation registry signal the active worker directly,
        while retaining its own latched cancellation state for status reporting.
        """
        if not isinstance(cancel_event, threading.Event):
            raise TypeError("cancel_event must be a threading.Event instance.")
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal:
                raise OperationNotActiveError(
                    f"Operation {operation.operation_id} is already {operation.status}."
                )
            if operation.cancel_requested or operation.cancel_event.is_set():
                operation.cancel_requested = True
                cancel_event.set()
            operation.worker_cancel_event = cancel_event
            operation.updated_at = _utc_now()
            return operation

    @staticmethod
    def _record_event_locked(
        operation: OperationRecord, message: str, *, phase: str | None = None,
        progress: dict[str, Any] | None = None, severity: str | None = None,
    ) -> None:
        """Append an ordered lifecycle event for the frontend Activity log."""
        normalized = str(message or "").strip()[:500]
        if not normalized:
            return
        resolved_severity = severity
        if resolved_severity is None:
            if re.search(r"\b(error|exception|traceback|fatal|failed|failure|could not|cannot|unable|invalid|timed? out)\b", normalized, re.I):
                resolved_severity = "error"
            elif re.search(r"\b(warning|warn|missing|unavailable|skipped|pending)\b", normalized, re.I):
                resolved_severity = "warning"
            else:
                resolved_severity = "info"
        phase_value = str(phase or operation.phase)[:80]
        stage = str((progress or {}).get("stage") or phase_value)[:80]
        if operation.events:
            last = operation.events[-1]
            if (last.get("message") == normalized and last.get("phase") == phase_value
                    and last.get("stage") == stage and last.get("severity") == resolved_severity):
                return
        operation.event_sequence += 1
        event: dict[str, Any] = {
            "sequence": operation.event_sequence,
            "timestamp": _utc_now(),
            "severity": resolved_severity,
            "phase": phase_value,
            "stage": stage,
            "message": normalized,
        }
        for key in ("percent", "bytes_processed", "total_bytes",
                    "metadata_fields_read", "metadata_fields_total", "cached"):
            value = (progress or {}).get(key)
            if isinstance(value, (str, int, float, bool)) or value is None:
                if key in (progress or {}):
                    event[key] = value
        operation.events.append(event)
        # Preserve diagnostics preferentially when the operation has unusually
        # many progress updates (for example a very large GGUF hash).
        while len(operation.events) > 512:
            info_index = next((i for i, item in enumerate(operation.events)
                               if item.get("severity") == "info"), None)
            operation.events.pop(info_index if info_index is not None else 0)

    def mark_running(self, operation_id: str) -> OperationRecord:
        """Mark an attached operation running unless cancellation already won."""
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal:
                raise OperationNotActiveError(
                    f"Operation {operation.operation_id} is already {operation.status}."
                )
            if operation.cancel_requested or operation.cancel_event.is_set():
                operation.status = "cancelling"
            else:
                operation.status = "running"
            operation.updated_at = _utc_now()
            self._record_event_locked(operation, "Operation started.")
            return operation

    def set_phase(
        self, operation_id: str, phase: str, *, message: str = ""
    ) -> OperationRecord:
        """Update the worker phase and optional user-visible status message."""
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal or self._cancellation_was_requested(operation):
                return operation
            operation.phase = str(phase).strip()[:80] or "running"
            if message:
                operation.message = str(message)[:500]
            operation.updated_at = _utc_now()
            if message:
                self._record_event_locked(operation, operation.message, phase=operation.phase)
            return operation

    def set_progress(
        self,
        operation_id: str,
        progress: dict[str, Any],
        *,
        phase: str | None = None,
        message: str = "",
    ) -> OperationRecord:
        """Publish bounded JSON-safe progress for a long-running operation."""
        if not isinstance(progress, dict):
            raise TypeError("progress must be a dictionary.")
        # Progress is status-only data. Keep it small and JSON-safe so one
        # operation cannot grow the registry indefinitely.
        safe_progress: dict[str, Any] = {}
        for key, value in list(progress.items())[:12]:
            if isinstance(value, (str, int, float, bool)) or value is None:
                safe_progress[str(key)[:48]] = value
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal or self._cancellation_was_requested(operation):
                return operation
            operation.progress = safe_progress
            if phase:
                operation.phase = str(phase).strip()[:80] or operation.phase
            if message:
                operation.message = str(message)[:500]
            operation.updated_at = _utc_now()
            if message:
                stage = str(safe_progress.get("stage") or "")
                self._record_event_locked(
                    operation, operation.message, phase=operation.phase, progress=safe_progress,
                    severity="warning" if stage.endswith("_warning") else None,
                )
            return operation

    def claim_phase(
        self,
        operation_id: str,
        expected_phases: tuple[str, ...],
        phase: str,
        *,
        message: str = "",
    ) -> bool:
        """Atomically claim a one-time workflow phase for a single request."""
        with self._lock:
            operation = self._get_locked(operation_id)
            if (
                operation.terminal
                or self._cancellation_was_requested(operation)
                or operation.phase not in expected_phases
            ):
                return False
            operation.phase = str(phase).strip()[:80] or "running"
            if operation.status == "starting":
                operation.status = "running"
            if message:
                operation.message = str(message)[:500]
            operation.updated_at = _utc_now()
            if message:
                self._record_event_locked(operation, operation.message, phase=operation.phase)
            return True

    def set_phase_if_not_cancelled(
        self,
        operation_id: str,
        phase: str,
        *,
        message: str = "",
        clear_message: bool = False,
    ) -> bool:
        """Claim a safe-point boundary only when cancellation has not won yet.

        ``clear_message`` removes any previous user-facing status without
        creating a new status event. This is useful for internal transitions
        that should not be surfaced as a separate user notification.
        """
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal or self._cancellation_was_requested(operation):
                return False
            operation.phase = str(phase).strip()[:80] or "running"
            if clear_message:
                operation.message = ""
            elif message:
                operation.message = str(message)[:500]
            operation.updated_at = _utc_now()
            if message:
                self._record_event_locked(operation, operation.message, phase=operation.phase)
            return True

    def set_cancellable(
        self,
        operation_id: str,
        cancellable: bool,
        *,
        phase: str | None = None,
        message: str = "",
    ) -> bool:
        """Change cancellation availability atomically with the cancellation check.

        Returns false when a cancellation request already won. This is used
        immediately before irreversible native cleanup begins.
        """
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal:
                return False
            if not cancellable and self._cancellation_was_requested(operation):
                return False
            operation.cancellable = bool(cancellable)
            if phase:
                operation.phase = str(phase).strip()[:80] or operation.phase
            if message:
                operation.message = str(message)[:500]
            operation.updated_at = _utc_now()
            if message:
                self._record_event_locked(operation, operation.message, phase=operation.phase)
            return True

    def apply_if_not_cancelled(
        self, operation_id: str, action: Callable[[], None]
    ) -> bool:
        """Apply a small result/cache publication only if Stop has not won yet."""
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal or self._cancellation_was_requested(operation):
                return False
            action()
            operation.updated_at = _utc_now()
            return True

    def complete_with_commit(
        self,
        operation_id: str,
        commit: Callable[[], None],
        *,
        message: str = "Completed.",
    ) -> bool:
        """Atomically publish completed work unless cancellation already won.

        The commit callback runs under the registry lock. A concurrent Stop
        either wins first (and prevents publication) or observes a completed
        operation after publication; it cannot race between the two states.
        """
        with self._lock:
            operation = self._get_locked(operation_id)
            if operation.terminal or self._cancellation_was_requested(operation):
                return False
            commit()
            self._finish_locked(operation, outcome="completed", message=message)
            return True

    def request_cancel(self, operation_id: str) -> OperationRecord:
        """Signal one cancellable operation; irreversible cleanup cannot be interrupted."""
        with self._lock:
            operation = self._get_locked(operation_id)
            if not operation.terminal and operation.cancellable:
                operation.cancel_requested = True
                operation.cancel_event.set()
                if operation.worker_cancel_event is not None:
                    operation.worker_cancel_event.set()
                operation.updated_at = _utc_now()
                if operation.status == "starting":
                    # No worker owns this operation yet, so cancellation is already safe.
                    operation.status = "cancelled"
                    operation.message = "Cancelled before work started."
                    operation.finished_at = operation.updated_at
                else:
                    operation.status = "cancelling"
                    operation.message = "Cancellation requested."
            elif not operation.terminal:
                operation.updated_at = _utc_now()
                operation.message = (
                    "Finishing an irreversible cleanup step; Stop is no longer available."
                )
            if operation.message:
                self._record_event_locked(
                    operation, operation.message, phase=operation.phase,
                    severity="warning" if operation.status in {"cancelling", "cancelled"} else "info",
                )
            return operation

    def raise_if_cancelled(self, operation_id: str) -> None:
        """Raise at a cooperative checkpoint when cancellation was requested."""
        operation = self.get(operation_id)
        if self._cancellation_was_requested(operation):
            raise OperationCancelledError(
                f"Operation {operation.operation_id} was cancelled."
            )

    def finish(
        self,
        operation_id: str,
        *,
        outcome: Literal["completed", "failed"] = "completed",
        message: str = "",
    ) -> OperationRecord:
        """Finish work after the owning backend worker reaches a safe point."""
        with self._lock:
            operation = self._get_locked(operation_id)
            return self._finish_locked(operation, outcome=outcome, message=message)

    def finish_if_not_cancelled(
        self,
        operation_id: str,
        *,
        outcome: Literal["completed", "failed"] = "completed",
        message: str = "",
    ) -> OperationRecord:
        """Finish client-observed work only when no cancellation is pending.

        The check and state transition are atomic. If Stop races with a finish
        request, the operation remains ``cancelling`` for its worker to resolve.
        """
        with self._lock:
            operation = self._get_locked(operation_id)
            if self._cancellation_was_requested(operation) and not operation.terminal:
                operation.cancel_requested = True
                return operation
            return self._finish_locked(operation, outcome=outcome, message=message)

    def _finish_locked(
        self,
        operation: OperationRecord,
        *,
        outcome: Literal["completed", "failed"],
        message: str,
    ) -> OperationRecord:
        """Apply one terminal transition while the registry lock is held."""
        if outcome not in {"completed", "failed"}:
            raise ValueError("Operation outcome must be 'completed' or 'failed'.")
        if operation.terminal:
            return operation
        if self._cancellation_was_requested(operation):
            operation.cancel_requested = True
            operation.status = "cancelled"
            operation.message = message or "Stopped by user."
        else:
            operation.status = outcome
            operation.message = str(
                message or ("Completed." if outcome == "completed" else "Failed.")
            )[:500]
        operation.updated_at = _utc_now()
        operation.finished_at = operation.updated_at
        self._record_event_locked(
            operation, operation.message, phase=operation.phase,
            severity="error" if operation.status == "failed" else (
                "warning" if operation.status == "cancelled" else "info"
            ),
        )
        self._prune_history_locked()
        return operation

    def request_cancel_active(self) -> list[dict[str, Any]]:
        """Request cancellation of every active cancellable operation.

        Application shutdown uses this before waiting for native workers and
        GPU locks. Operations already inside a non-cancellable cleanup boundary
        remain active and are allowed to finish normally.
        """
        with self._lock:
            operation_ids = [
                operation_id
                for operation_id, operation in self._operations.items()
                if not operation.terminal
            ]
            for operation_id in operation_ids:
                self.request_cancel(operation_id)
            return [
                self._get_locked(operation_id).snapshot()
                for operation_id in operation_ids
            ]

    def list(self, *, active_only: bool = True) -> list[dict[str, Any]]:
        """Return operation snapshots, newest first."""
        with self._lock:
            records = list(self._operations.values())
            if active_only:
                records = [record for record in records if record.status in _ACTIVE_STATUSES]
            records.reverse()
            # Lists are used for lightweight operation discovery, not event
            # streaming. Detailed Activity events are fetched by operation ID.
            return [record.snapshot(include_events=False) for record in records]

    def _get_locked(self, operation_id: str) -> OperationRecord:
        operation = self._operations.get(str(operation_id))
        if operation is None:
            raise OperationNotFoundError(operation_id)
        return operation

    def _prune_history_locked(self) -> None:
        terminal_ids = [
            operation_id
            for operation_id, operation in self._operations.items()
            if operation.terminal
        ]
        while len(terminal_ids) > self._history_limit:
            oldest_id = terminal_ids.pop(0)
            self._operations.pop(oldest_id, None)
