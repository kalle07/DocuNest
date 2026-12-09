"""Small synchronization primitives shared by the local services."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Iterator


class ReadWriteLock:
    """Writer-preferring read/write lock with re-entrant writes.

    Readers may run together. A waiting writer prevents new readers from
    entering, avoiding starvation during repeated vector searches. Write-lock
    re-entry is supported for nested maintenance helpers; read-to-write
    upgrades are deliberately rejected because they can deadlock.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._readers: dict[int, int] = {}
        self._writer_id: int | None = None
        self._writer_depth = 0
        self._waiting_writers = 0

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()

    def acquire_read(self) -> None:
        thread_id = threading.get_ident()
        with self._condition:
            # Writer may safely inspect/read its own protected state.
            if self._writer_id == thread_id:
                self._readers[thread_id] = self._readers.get(thread_id, 0) + 1
                return
            # Existing readers may re-enter even while a writer is queued.
            reentrant_reader = self._readers.get(thread_id, 0) > 0
            while self._writer_id is not None or (self._waiting_writers and not reentrant_reader):
                self._condition.wait()
            self._readers[thread_id] = self._readers.get(thread_id, 0) + 1

    def release_read(self) -> None:
        thread_id = threading.get_ident()
        with self._condition:
            count = self._readers.get(thread_id, 0)
            if count <= 0:
                raise RuntimeError("ReadWriteLock read lock released by a non-reader.")
            if count == 1:
                del self._readers[thread_id]
            else:
                self._readers[thread_id] = count - 1
            self._condition.notify_all()

    def acquire_write(self) -> None:
        thread_id = threading.get_ident()
        with self._condition:
            if self._writer_id == thread_id:
                self._writer_depth += 1
                return
            if self._readers.get(thread_id):
                raise RuntimeError("ReadWriteLock does not support read-to-write upgrades.")
            self._waiting_writers += 1
            try:
                while self._writer_id is not None or self._readers:
                    self._condition.wait()
                self._writer_id = thread_id
                self._writer_depth = 1
            finally:
                self._waiting_writers -= 1

    def release_write(self) -> None:
        thread_id = threading.get_ident()
        with self._condition:
            if self._writer_id != thread_id or self._writer_depth <= 0:
                raise RuntimeError("ReadWriteLock write lock released by a non-writer.")
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer_id = None
                self._condition.notify_all()
