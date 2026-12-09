"""Ingestion jobs operations for KnowledgeStore."""

from __future__ import annotations

import json
import uuid
from typing import Any
from ..knowledge_common import _now


class IngestionJobOperations:
    """Provide ingestion jobs operations to KnowledgeStore."""

    def recover_interrupted_jobs(self) -> list[str]:
        """Mark jobs from a previous process as interrupted, never silently queued."""
        now = _now()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id FROM index_jobs WHERE status IN ('queued','running','cancelling')"
            ).fetchall()
            job_ids = [str(row["id"]) for row in rows]
            if job_ids:
                connection.execute(
                    "UPDATE index_jobs SET status='interrupted',phase='interrupted',"
                    "message='Application stopped before this job finished. Select the source files to start it again.',"
                    "updated_at=? WHERE status IN ('queued','running','cancelling')",
                    (now,),
                )
        return job_ids

    def create_job(self, total: int) -> str:
        job_id, now = uuid.uuid4().hex, _now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO index_jobs(id,status,total_items,started_at,updated_at) VALUES(?,?,?,?,?)",
                (job_id, "queued", total, now, now),
            )
        return job_id

    def update_job(self, job_id: str, **values: Any) -> None:
        allowed = {
            "status", "total_items", "completed_items", "current_item", "message", "errors_json",
            "phase", "phase_completed", "phase_total", "rate_per_second", "elapsed_seconds", "details_json", "results_json",
        }
        assignments, parameters = [], []
        for key, value in values.items():
            if key not in allowed:
                continue
            if key in {"errors_json", "details_json", "results_json"} and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            assignments.append(f"{key}=?")
            parameters.append(value)
        assignments.append("updated_at=?")
        parameters.extend((_now(), job_id))
        with self._connection() as connection:
            connection.execute(f"UPDATE index_jobs SET {','.join(assignments)} WHERE id=?", parameters)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM index_jobs WHERE id=?", (job_id,)).fetchone()
        result = self._dict(row)
        if result:
            try:
                result["errors"] = json.loads(result.pop("errors_json"))
            except (ValueError, TypeError):
                result["errors"] = []
            try:
                result["details"] = json.loads(result.pop("details_json", "{}"))
            except (ValueError, TypeError):
                result["details"] = {}
            try:
                result["results"] = json.loads(result.pop("results_json", "[]"))
            except (ValueError, TypeError):
                result["results"] = []
            total = int(result.get("phase_total") or 0)
            completed = int(result.get("phase_completed") or 0)
            result["phase_percent"] = round(min(100.0, completed * 100.0 / total), 1) if total else 0.0
        return result
