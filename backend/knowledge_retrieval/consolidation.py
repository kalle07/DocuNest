"""Per-query scoring and cross-query candidate consolidation."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


class QueryConsolidationMixin:
    """Focused retrieval responsibilities for QueryConsolidationMixin."""

    @staticmethod
    def _is_better_query_candidate(
        candidate: dict[str, Any],
        current: dict[str, Any],
        *,
        reranker_used: bool,
    ) -> bool:
        """Choose the strongest duplicate occurrence across independent queries.

        Cross-encoder scores are higher-is-better. Without a reranker, vector
        distance is lower-is-better. Exact ties keep the earlier query's row.
        """
        if reranker_used:
            candidate_score = float(candidate.get("rerank_score", float("-inf")))
            current_score = float(current.get("rerank_score", float("-inf")))
            return candidate_score > current_score

        candidate_distance = float(candidate.get("distance", float("inf")))
        current_distance = float(current.get("distance", float("inf")))
        return candidate_distance < current_distance


    @staticmethod
    def _candidate_sort_value(
        item: dict[str, Any], *, reranker_used: bool,
    ) -> float:
        """Return a sortable score; reranker is higher-is-better, distance lower-is-better."""
        if reranker_used:
            try:
                return -float(item.get("rerank_score", float("-inf")))
            except (TypeError, ValueError):
                return float("inf")
        try:
            return float(item.get("distance", float("inf")))
        except (TypeError, ValueError):
            return float("inf")


    @classmethod
    def _merge_query_occurrence(
        cls,
        current: dict[str, Any] | None,
        candidate: dict[str, Any],
        *,
        reranker_used: bool,
    ) -> dict[str, Any]:
        """Consolidate one chunk's query hits while retaining every query score."""
        if current is None:
            return dict(candidate)

        query_sources = list(current.get("query_sources", []))
        matched_queries = list(current.get("matched_queries", []))
        embedding_ranks = list(current.get("embedding_query_ranks", []))
        rank_details = list(current.get("query_rank_details", []))
        for value in candidate.get("query_sources", []):
            if value not in query_sources:
                query_sources.append(value)
        for value in candidate.get("matched_queries", []):
            if value not in matched_queries:
                matched_queries.append(value)
        embedding_ranks.extend(candidate.get("embedding_query_ranks", []))
        rank_details.extend(candidate.get("query_rank_details", []))

        representative = (
            candidate if cls._is_better_query_candidate(
                candidate, current, reranker_used=reranker_used
            ) else current
        )
        merged = dict(representative)
        merged["query_sources"] = query_sources
        merged["matched_queries"] = matched_queries
        merged["embedding_query_ranks"] = embedding_ranks
        merged["query_rank_details"] = rank_details
        return merged


    def _rerank_and_consolidate_query_results(
        self,
        clean_queries: list[str],
        query_result_sets: list[list[dict[str, Any]]],
        docs: dict[tuple[str, str], dict[str, Any]],
        *,
        result_count: int,
        reranker_used: bool,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        """Rerank each query independently and consolidate repeated chunk IDs.

        Every query hit is scored before cross-query identity consolidation.
        The strongest occurrence represents a repeated candidate, while all
        query-specific scores and ranks remain attached to that representative.
        """
        all_query_hits: dict[tuple[str, ...], dict[str, Any]] = {}
        selected_chunk_keys: list[tuple[str, ...]] = []
        selected_chunk_key_set: set[tuple[str, ...]] = set()
        selected_group_signatures: set[tuple[tuple[str, ...], ...]] = set()
        per_query_counts: list[int] = []
        per_query_selected_counts: list[int] = []
        per_query_reranker_calls: list[int] = []
        all_candidate_keys: set[tuple[str, ...]] = set()

        for query_index, (query_text, query_results) in enumerate(zip(clean_queries, query_result_sets)):
            self._check_retrieval_cancel(cancel_event)
            per_query_counts.append(len(query_results))

            prepared: list[dict[str, Any]] = []
            for embedding_rank, result in enumerate(query_results, start=1):
                self._check_retrieval_cancel(cancel_event)
                document_id = result.get("document_id")
                index_version = str(result.get("index_version") or "")
                doc = docs.get((str(document_id), index_version), {})
                result["source_path"] = __import__("pathlib").Path(
                    doc.get("source_path") or "Unknown source"
                ).name
                result["source"] = result["source_path"]
                result["embedding_model"] = doc.get("embedding_model")
                result["chunker_version"] = doc.get("chunker_version")
                result["chunk_size"] = doc.get("chunk_size")
                result["chunk_overlap"] = doc.get("chunk_overlap")
                result["distance"] = float(result.get("_distance") or 0.0)
                result["embedding_rank"] = int(result.get("_vector_rank") or embedding_rank)
                result["embedding_query_ranks"] = [{
                    "query_index": query_index + 1,
                    "rank": embedding_rank,
                }]
                result["query_sources"] = [query_index]
                result["matched_queries"] = [query_text]
                result["query_rank_details"] = []
                prepared.append(result)
                all_candidate_keys.add(self._retrieval_candidate_key(result))

            if reranker_used and prepared:
                self._check_retrieval_cancel(cancel_event)
                # Preserve raw candidate text for independent reranking. No
                # overlap or content-based deduplication occurs before scoring.
                with self.reranker_lock:
                    scores = self.reranker.rank(
                        query_text, [item.get("text", "") for item in prepared]
                    )
                self._check_retrieval_cancel(cancel_event)
                for index, item in enumerate(prepared):
                    item["rerank_score"] = float(scores[index]) if index < len(scores) else 0.0
                prepared.sort(key=lambda item: item.get("rerank_score", 0.0), reverse=True)
                per_query_reranker_calls.append(1)
            else:
                prepared.sort(key=lambda item: item.get("distance", float("inf")))
                per_query_reranker_calls.append(0)

            # Keep ranks for the full reranked list so later context vacancies
            # can be filled from the correctly ordered tail.
            for query_rank, item in enumerate(prepared, start=1):
                item["rerank_rank"] = query_rank if reranker_used else None
                item["query_rank_details"] = [{
                    "query_index": query_index + 1,
                    "query_count": len(clean_queries),
                    "query": query_text,
                    "embedding_rank": item.get("embedding_rank"),
                    "rerank_rank": item.get("rerank_rank"),
                    "rerank_score": item.get("rerank_score"),
                    "distance": item.get("distance"),
                }]

            # Consolidate overlap groups only after every original candidate
            # has received its own reranker score. Select Top-K groups, not
            # Top-K raw chunks, so overlapping small/large chunks consume one
            # context slot while both retain their independent scores.
            query_groups = self._build_ranked_chat_context_groups(
                prepared, reranker_used=reranker_used
            )
            query_selected_groups = query_groups[:result_count]
            per_query_selected_counts.append(len(query_selected_groups))
            for group in query_selected_groups:
                member_keys = tuple(sorted(
                    self._retrieval_candidate_key(member)
                    for member in group["members"]
                ))
                selected_group_signatures.add(member_keys)
                for member in group["members"]:
                    stable_key = self._retrieval_candidate_key(member)
                    if stable_key not in selected_chunk_key_set:
                        selected_chunk_key_set.add(stable_key)
                        selected_chunk_keys.append(stable_key)

            # Preserve the strongest occurrence from the complete per-query
            # ranking, including a better occurrence below that query's Top-K.
            for item in prepared:
                stable_key = self._retrieval_candidate_key(item)
                current = all_query_hits.get(stable_key)
                all_query_hits[stable_key] = self._merge_query_occurrence(
                    current, item, reranker_used=reranker_used
                )

        return {
            "all_query_hits": all_query_hits,
            "selected_chunk_keys": selected_chunk_keys,
            "selected_chunk_key_set": selected_chunk_key_set,
            "selected_group_count": len(selected_group_signatures),
            "selected_group_signatures": selected_group_signatures,
            "per_query_counts": per_query_counts,
            "per_query_selected_counts": per_query_selected_counts,
            "per_query_reranker_calls": per_query_reranker_calls,
            "all_candidate_keys": all_candidate_keys,
        }
