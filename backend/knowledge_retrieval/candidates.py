"""Vector candidate acquisition and profile-aware candidate identity."""

from __future__ import annotations

import threading
from typing import Any

from ..knowledge_common import KnowledgeRetrievalCancelled, VECTOR_SEARCH_METRIC


class RetrievalCandidatesMixin:
    """Focused retrieval responsibilities for RetrievalCandidatesMixin."""

    @staticmethod
    def _check_retrieval_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeRetrievalCancelled("Knowledge retrieval stopped by user.")


    @staticmethod
    def _retrieval_chunk_identity(item: dict[str, Any]) -> tuple[str, ...] | None:
        """Identify the same chunk within one document and chunk-size profile.

        A duplicate is the same stable chunk ID from the same source document
        and same chunk-size profile. Different documents are always independent.
        The same chunk ID from another chunk-size profile is also independent,
        because those are separately indexed retrieval candidates.

        Text equality alone is deliberately not enough: two distinct chunk IDs
        can legitimately contain identical text and must not be collapsed.
        """
        document_id = str(item.get("document_id") or "")
        chunk_id = str(item.get("chunk_id") or "")
        if not document_id or not chunk_id:
            return None

        chunk_size = item.get("chunk_size")
        if chunk_size is not None:
            profile_key = ("chunk-size", str(chunk_size))
        else:
            index_version = str(item.get("index_version") or "")
            if not index_version:
                return None
            profile_key = ("index-version", index_version)

        return ("document-chunk", document_id, *profile_key, chunk_id)


    @classmethod
    def _retrieval_candidate_key(cls, item: dict[str, Any]) -> tuple[str, ...]:
        """Return a stable document/profile/chunk key for cross-query merging."""
        identity = cls._retrieval_chunk_identity(item)
        if identity is not None:
            return identity

        # When chunk_id is absent, chunk_index is a profile-scoped fallback.
        # If neither stable identifier nor document/profile is present, keep
        # this row independent rather than accidentally merging unrelated rows.
        document_id = str(item.get("document_id") or "")
        chunk_token = item.get("chunk_id")
        if chunk_token in (None, ""):
            chunk_index = item.get("chunk_index")
            if chunk_index is None:
                return ("unidentified-candidate", str(id(item)))
            chunk_token = f"chunk-index:{chunk_index}"

        chunk_size = item.get("chunk_size")
        if chunk_size is not None:
            profile_key = ("chunk-size", str(chunk_size))
        else:
            index_version = str(item.get("index_version") or "")
            if not index_version:
                return ("unidentified-candidate", str(id(item)))
            profile_key = ("index-version", index_version)
        if not document_id:
            return ("unidentified-candidate", str(id(item)))
        return ("document-chunk", document_id, *profile_key, str(chunk_token))


    def _search_unique_vector_candidates(
        self,
        table: Any,
        query_vector: list[float],
        filter_expr: str,
        target_count: int,
        cancel_event: threading.Event | None,
        profiles_by_version: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Retrieve enough ranked candidates after profile-aware exact deduplication.

        Search starts with the requested candidate count. Exact duplicates are
        removed only when they belong to the same document and chunk-size
        profile. If that creates vacancies, the vector search is repeated with
        a larger limit and lower-ranked candidates refill those vacancies.
        Identical text from another document, or another chunk-size profile of
        the same document, remains a separate candidate. The returned rank
        remains the original vector rank, including gaps left by duplicates.
        """
        target_count = max(1, int(target_count))
        requested_limit = target_count
        max_available: int | None = None
        count_rows = getattr(table, "count_rows", None)
        if callable(count_rows):
            try:
                try:
                    max_available = int(count_rows(filter=filter_expr))
                except TypeError:
                    # Lightweight table doubles and older wrappers may expose
                    # count_rows() without a filter parameter. This is a safe
                    # upper bound because it counts the whole vector table.
                    max_available = int(count_rows())
                if max_available <= 0:
                    # Some table wrappers expose only an unfiltered count and
                    # test doubles may not reflect their query-specific rows.
                    # Treat zero as unknown; the result length still detects
                    # exhaustion after the first search.
                    max_available = None
            except Exception:
                max_available = None

        while True:
            self._check_retrieval_cancel(cancel_event)
            if max_available is not None:
                requested_limit = min(requested_limit, max_available)
            search = table.search(query_vector)
            set_metric = getattr(search, "metric", None)
            if not callable(set_metric):
                raise RuntimeError(
                    "The installed LanceDB query builder cannot explicitly select a vector metric. "
                    "Update LanceDB to a version that supports query.metric()."
                )
            search = set_metric(VECTOR_SEARCH_METRIC)
            nprobes = getattr(search, "nprobes", None)
            if callable(nprobes):
                search = nprobes(10)
            raw_results = search.where(filter_expr).limit(requested_limit).to_list()
            raw_results.sort(
                key=lambda item: float(
                    item.get("_distance") if item.get("_distance") is not None else float("inf")
                )
            )
            # Chunk size belongs to the selected document-index profile rather
            # than the vector row schema. Attach it before deduplication so the
            # identity check can preserve same-text chunks indexed at different
            # sizes, including rows that happen to reuse a chunk_id.
            for result in raw_results:
                profile_key = (
                    str(result.get("document_id") or ""),
                    str(result.get("index_version") or ""),
                )
                profile = (profiles_by_version or {}).get(profile_key, {})
                if profile.get("chunk_size") is not None:
                    result["chunk_size"] = profile["chunk_size"]
                if profile.get("chunk_overlap") is not None:
                    result["chunk_overlap"] = profile["chunk_overlap"]
                if profile.get("chunker_version"):
                    result["chunker_version"] = profile["chunker_version"]

            unique_results: list[dict[str, Any]] = []
            seen_identities: set[tuple[str, ...]] = set()
            for vector_rank, result in enumerate(raw_results, start=1):
                result["_vector_rank"] = vector_rank
                identity = self._retrieval_candidate_key(result)
                if identity in seen_identities:
                    continue
                seen_identities.add(identity)
                unique_results.append(result)
                if len(unique_results) >= target_count:
                    break

            if len(unique_results) >= target_count:
                return unique_results[:target_count], len(raw_results)
            if len(raw_results) < requested_limit:
                return unique_results, len(raw_results)
            if max_available is not None and requested_limit >= max_available:
                return unique_results, len(raw_results)

            next_limit = max(requested_limit + 1, requested_limit * 2)
            if max_available is not None:
                next_limit = min(next_limit, max_available)
            if next_limit <= requested_limit:
                return unique_results, len(raw_results)
            requested_limit = next_limit
