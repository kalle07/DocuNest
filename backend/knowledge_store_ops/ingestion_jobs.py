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
        values = {key: value for key, value in values.items() if key in allowed}
        assignments, parameters = [], []
        with self._connection() as connection:
            # Progress details are replaced frequently. Keep warning messages
            # separately inside that JSON object so a later normal progress
            # update cannot erase a warning before the UI polls the job again.
            if "details_json" in values or values.get("phase") == "warning":
                row = connection.execute(
                    "SELECT details_json FROM index_jobs WHERE id=?", (job_id,)
                ).fetchone()
                try:
                    current_details = json.loads(row["details_json"] or "{}") if row else {}
                except (ValueError, TypeError):
                    current_details = {}
                if not isinstance(current_details, dict):
                    current_details = {}

                incoming_details = values.get("details_json", {})
                if isinstance(incoming_details, str):
                    try:
                        incoming_details = json.loads(incoming_details)
                    except (ValueError, TypeError):
                        incoming_details = {}
                if not isinstance(incoming_details, dict):
                    incoming_details = {}
                else:
                    incoming_details = dict(incoming_details)

                current_warnings = current_details.get("warnings")
                warnings = (
                    [str(item) for item in current_warnings if str(item).strip()]
                    if isinstance(current_warnings, list) else []
                )
                incoming_warnings = incoming_details.get("warnings")
                for warning in incoming_warnings if isinstance(incoming_warnings, list) else []:
                    text = str(warning).strip()
                    if text and text not in warnings:
                        warnings.append(text)
                message = str(values.get("message") or "").strip()
                if values.get("phase") == "warning" or message.upper().startswith("WARNING:"):
                    if message and message not in warnings:
                        warnings.append(message)
                if warnings:
                    incoming_details["warnings"] = warnings[-100:]
                values["details_json"] = incoming_details

            for key, value in values.items():
                if key in {"errors_json", "details_json", "results_json"} and not isinstance(value, str):
                    value = json.dumps(value, ensure_ascii=False)
                assignments.append(f"{key}=?")
                parameters.append(value)
            assignments.append("updated_at=?")
            parameters.extend((_now(), job_id))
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
