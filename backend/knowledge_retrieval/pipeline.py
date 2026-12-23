"""Single/multi-query retrieval orchestration and service entry points."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any


class RetrievalPipelineMixin:
    """Focused retrieval responsibilities for RetrievalPipelineMixin."""

    def retrieve(self, query: str, *, library_id: str, document_ids: list[str],
                 candidate_count: int = 30, result_count: int = 10, use_reranker: bool = True,
                 chat_id: str | None = None,
                 cancel_event: threading.Event | None = None) -> dict[str, Any]:
        """Backward-compatible single-query retrieval wrapper."""
        return self.retrieve_multi_query(
            [query], rerank_query=query, library_id=library_id, document_ids=document_ids,
            candidate_count=candidate_count, result_count=result_count,
            use_reranker=use_reranker, chat_id=chat_id, cancel_event=cancel_event,
        )


    def retrieve_multi_query(
        self, queries: list[str], *, rerank_query: str, library_id: str,
        document_ids: list[str], candidate_count: int = 30, result_count: int = 10,
        use_reranker: bool = True, chat_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Keep the embedder and selected vector DB paired for the full retrieval."""
        with self.library_switch_lock:
            return self._retrieve_multi_query_locked(
                queries, rerank_query=rerank_query, library_id=library_id,
                document_ids=document_ids, candidate_count=candidate_count,
                result_count=result_count, use_reranker=use_reranker,
                chat_id=chat_id, cancel_event=cancel_event,
            )


    def _retrieve_multi_query_locked(
        self, queries: list[str], *, rerank_query: str, library_id: str,
        document_ids: list[str], candidate_count: int = 30, result_count: int = 10,
        use_reranker: bool = True, chat_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Embed and retrieve sequentially, reranking each query's candidates separately.

        A normal chat turn searches with its original user request. When three
        reviewed search questions are supplied, those become three independent
        search targets for the same selected embedder and vector database.
        Each query independently reranks its candidate pool and selects up to
        result_count passages. Repeated chunk identities across queries collapse
        to one source: the occurrence with the highest reranker score is the
        representative, while all per-query score/rank details remain available.
        """
        self._check_retrieval_cancel(cancel_event)
        if getattr(self, "registry_enabled", False):
            self.ensure_library_active(library_id)
        clean_queries = [str(item).strip() for item in queries if str(item).strip()][:3]
        if not clean_queries:
            clean_queries = [str(rerank_query).strip()]
        try:
            result_count = max(1, min(1000, int(result_count)))
            candidate_count = max(result_count, min(1000, max(1, int(candidate_count))))
        except (TypeError, ValueError) as exc:
            raise ValueError("Knowledge candidate_count and result_count must be integers.") from exc
        if use_reranker and self.reranker is None:
            try:
                self.ensure_reranker_loaded()
            except Exception:
                # Reranking remains optional: preserve vector-only retrieval
                # when the saved reranker is unavailable or cannot initialize.
                import logging

                logging.getLogger(__name__).exception(
                    "Could not lazily reload the saved reranker; continuing without reranking."
                )
        reranker_loaded = self.reranker is not None
        reranker_used = bool(use_reranker and reranker_loaded)
        # The embedder retrieves only the final Top-K when reranking is off or
        # unavailable. The larger candidate pool is used only when a reranker
        # will actually score those candidates.
        vector_candidate_limit = candidate_count if reranker_used else result_count
        if not document_ids:
            return {
                "retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": "", "queries": clean_queries,
                "used_reranker": False,
                "diagnostics": {
                    "state": "no_selected_profiles", "selected_profile_count": 0,
                    "embedder_query_count": 0, "vector_candidate_count": 0,
                    "source_count": 0, "reranker_state": "not_run",
                },
            }
        if self.embedder is None:
            raise RuntimeError("Select a library with a registered embedder before using document retrieval.")

        indexed_identity = self.store._parse_setting(self.store.settings().get("indexed_embedder_identity"))
        current_identity = self.embedder_identity or (
            self._model_identity(self.embedder_path) if self.embedder_path else None
        )
        if (not getattr(self, "registry_enabled", False)
                and indexed_identity and current_identity != indexed_identity):
            raise RuntimeError("The loaded embedder does not match the model used to create the knowledge index.")

        docs = {
            (str(item["id"]), str(item["active_index_version"])): item
            for item in document_ids
            if isinstance(item, dict) and item.get("id") and item.get("active_index_version")
        }
        if not docs:
            resolved = self.store.resolve_explicit_documents(
                library_id, [], [str(item) for item in document_ids]
            )
            docs = {
                (str(row["id"]), str(row["active_index_version"])): row
                for row in resolved
            }
        if not docs:
            return {
                "retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": "", "queries": clean_queries,
                "used_reranker": False,
                "diagnostics": {
                    "state": "no_selected_profiles", "selected_profile_count": 0,
                    "embedder_query_count": 0, "vector_candidate_count": 0,
                    "source_count": 0, "reranker_state": "not_run",
                },
            }

        self._check_retrieval_cancel(cancel_event)
        _db, table = self._vector_db()
        pairs = list(docs)
        ids = [document_id for document_id, _version in pairs]
        versions = [version for _document_id, version in pairs]
        if not all(re.fullmatch(r"[0-9a-fA-F-]{32,36}", value) for value in ids + versions):
            raise ValueError("Invalid internal document or index version identifier.")
        filter_expr = " OR ".join(
            f"(document_id = '{document_id}' AND index_version = '{version}')"
            for document_id, version in pairs
        )

        # Embed queries before acquiring the vector read lock. All query searches
        # then share one short read section, so a deletion/compaction cannot split
        # a multi-query retrieval across different vector-store states. Reranking
        # happens after releasing the lock and therefore does not block maintenance.
        query_vectors: list[list[float]] = []
        for query_text in clean_queries:
            self._check_retrieval_cancel(cancel_event)
            with self.embedder_lock:
                query_vectors.append(self._embed_text(query_text, purpose="query"))
        self._check_retrieval_cancel(cancel_event)

        query_result_sets: list[list[dict[str, Any]]] = []
        per_query_raw_candidate_counts: list[int] = []
        with self.vector_access_lock.read_lock():
            for query_vector in query_vectors:
                self._check_retrieval_cancel(cancel_event)
                query_results, raw_candidate_count = self._search_unique_vector_candidates(
                    table, query_vector, filter_expr, vector_candidate_limit, cancel_event,
                    profiles_by_version=docs,
                )
                query_result_sets.append(query_results)
                per_query_raw_candidate_counts.append(raw_candidate_count)
        self._check_retrieval_cancel(cancel_event)

        # Score each query independently, then consolidate duplicate chunk IDs
        # using the strongest reranker occurrence while retaining all query hits.
        consolidated = self._rerank_and_consolidate_query_results(
            clean_queries, query_result_sets, docs,
            result_count=result_count, reranker_used=reranker_used,
            cancel_event=cancel_event,
        )
        all_query_hits = consolidated["all_query_hits"]
        selected_chunk_key_set = consolidated["selected_chunk_key_set"]
        target_group_count = consolidated["selected_group_count"]
        per_query_counts = consolidated["per_query_counts"]
        per_query_selected_counts = consolidated["per_query_selected_counts"]
        per_query_reranker_calls = consolidated["per_query_reranker_calls"]
        all_candidate_keys = consolidated["all_candidate_keys"]
        selected = [all_query_hits[key] for key in consolidated["selected_chunk_keys"]]
        refill_candidates = [
            item for key, item in all_query_hits.items()
            if key not in selected_chunk_key_set
        ]
        candidate_count = len(all_candidate_keys)
        if not selected:
            return {
                "retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": "",
                "queries": clean_queries, "per_query_candidates": per_query_counts,
                "per_query_raw_candidates": per_query_raw_candidate_counts,
                "per_query_selected": per_query_selected_counts,
                "candidate_count": candidate_count, "used_reranker": False,
                "per_query_reranker_calls": per_query_reranker_calls,
                "diagnostics": {
                    "state": "no_matches", "selected_profile_count": len(docs),
                    "embedder_query_count": len(query_vectors), "vector_candidate_count": candidate_count,
                    "source_count": 0,
                    "reranker_state": ("not_loaded" if use_reranker and not reranker_loaded
                                       else ("disabled" if not use_reranker else "no_candidates")),
                },
            }

        self._check_retrieval_cancel(cancel_event)
        with self.vector_access_lock.read_lock():
            current_document_versions = self.store.current_retrieval_document_ids(
                library_id, list(docs.values())
            )
            selected = [
                item for item in selected
                if (str(item.get("document_id") or ""), str(item.get("index_version") or ""))
                in current_document_versions
            ]
            refill_candidates = [
                item for item in refill_candidates
                if (str(item.get("document_id") or ""), str(item.get("index_version") or ""))
                in current_document_versions
            ]
            if not selected:
                return {
                    "retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": "",
                    "queries": clean_queries, "per_query_candidates": per_query_counts,
                    "per_query_raw_candidates": per_query_raw_candidate_counts,
                    "per_query_selected": per_query_selected_counts,
                    "candidate_count": candidate_count, "used_reranker": False,
                    "per_query_reranker_calls": per_query_reranker_calls,
                    "diagnostics": {
                        "state": "stale_results", "selected_profile_count": len(docs),
                        "embedder_query_count": len(query_vectors),
                        "vector_candidate_count": candidate_count, "source_count": 0,
                        "reranker_state": ("used" if reranker_used else
                                           ("not_loaded" if use_reranker and not reranker_loaded else "disabled")),
                    },
                }
            # Keep original source cards separate from the merged chat context.
            display_items, chat_sources, sources = self._build_retrieval_context_outputs(
                selected, refill_candidates, target_group_count=target_group_count,
                reranker_used=reranker_used, cancel_event=cancel_event,
            )
            retrieval_id = self.store.record_retrieval(
                chat_id, library_id, str(rerank_query), display_items, reranker_used
            )
        prompt_context = self._build_retrieval_prompt_context(chat_sources)
        return {
            "retrieval_id": retrieval_id, "sources": sources, "chat_sources": chat_sources, "prompt_context": prompt_context,
            "used_reranker": reranker_used, "candidate_count": candidate_count,
            "per_query_candidates": per_query_counts,
            "per_query_raw_candidates": per_query_raw_candidate_counts,
            "per_query_selected": per_query_selected_counts,
            "per_query_reranker_calls": per_query_reranker_calls,
            "queries": clean_queries,
            "diagnostics": {
                "state": "retrieved", "selected_profile_count": len(docs),
                "embedder_query_count": len(query_vectors),
                "vector_candidate_count": candidate_count, "source_count": len(sources),
                "chat_context_count": len(chat_sources),
                "merged_passage_count": sum(1 for item in chat_sources if item.get("is_merged")),
                "reranker_state": ("used" if reranker_used else
                                   ("not_loaded" if use_reranker and not reranker_loaded else "disabled")),
            },
        }


    def _chat_embedder_load_state(
        self, config: dict[str, Any], documents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Describe whether a chat's selected library needs a different embedder.

        This method is deliberately read-only: it never activates a library or
        loads a native model. The browser uses it as a preflight before starting
        retrieval so the notice is visible while the model transition happens.
        """
        base = {
            "embedder_load_required": False,
            "embedder_name": None,
            "library_id": str(config.get("library_id") or "") or None,
            "has_selected_documents": bool(documents),
        }
        if not config.get("enabled") or not documents or not getattr(self, "registry_enabled", False):
            return base

        library_id = str(config.get("library_id") or "")
        library = self.store.get_library(library_id) if library_id else None
        target_embedder_id = str((library or {}).get("embedder_id") or "")
        if not target_embedder_id:
            return base

        registered = self.store.get_embedder(target_embedder_id)
        target_name = str((registered or {}).get("model_name") or "").strip() or None
        base.update({
            "embedder_load_required": bool(
                target_embedder_id != str(getattr(self, "active_embedder_id", None) or "")
                or getattr(self, "embedder", None) is None
                or str(getattr(self, "embedder_identity", "") or "") != target_embedder_id
            ),
            "embedder_id": target_embedder_id,
            "embedder_name": target_name,
        })
        return base

    def get_chat_retrieval_preflight(self, chat_id: str) -> dict[str, Any]:
        """Return the read-only embedder preflight for the chat's current context."""
        config, documents = self.store.resolve_chat_documents(chat_id)
        state = self._chat_embedder_load_state(config, documents)
        state["retrieval_enabled"] = bool(config.get("enabled"))
        state["selected_document_count"] = len(documents)
        return state

    def _active_embedder_display_name(self) -> str | None:
        """Return the registered name for the native embedder actually loaded."""
        if getattr(self, "registry_enabled", False):
            active_id = str(getattr(self, "active_embedder_id", None) or "")
            if active_id:
                try:
                    record = self.store.get_embedder(active_id)
                except Exception:
                    # Diagnostics must never turn a completed retrieval into a failure.
                    record = None
                if record:
                    name = str(record.get("model_name") or "").strip()
                    if name:
                        return name
                    model_path = str(record.get("model_path") or "").strip()
                    if model_path:
                        return Path(model_path).name

        loaded_path = str(getattr(self, "embedder_path", None) or "").strip()
        if loaded_path:
            display_name = getattr(self, "_knowledge_model_display_name", None)
            if callable(display_name):
                try:
                    name = str(display_name(loaded_path) or "").strip()
                    if name:
                        return name
                except Exception:
                    pass
            return Path(loaded_path).name
        return None

    def retrieve_for_chat(self, chat_id: str, query: str,
                          search_queries: list[str] | None = None,
                          cancel_event: threading.Event | None = None) -> dict[str, Any]:
        # Resolve the shared retrieval context before deciding which native
        # embedder/vector database is needed. This is the single point where a
        # standalone chat or topic context becomes an actual retrieval target.
        config, documents = self.store.resolve_chat_documents(chat_id)
        if not config.get("enabled"):
            return {
                "retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": "",
                "diagnostics": {
                    "state": "disabled", "selected_profile_count": len(documents),
                    "embedder_query_count": 0, "vector_candidate_count": 0,
                    "source_count": 0, "reranker_state": "not_run",
                },
            }
        if not documents:
            return {
                "retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": "",
                "diagnostics": {
                    "state": "no_selected_profiles", "selected_profile_count": 0,
                    "embedder_query_count": 0, "vector_candidate_count": 0,
                    "source_count": 0, "reranker_state": "not_run",
                },
            }

        embedder_state = self._chat_embedder_load_state(config, documents)
        embedder_load_required = bool(embedder_state.get("embedder_load_required"))
        if getattr(self, "registry_enabled", False):
            library_id = str(config.get("library_id") or "")
            if library_id:
                self.ensure_library_active(library_id)

        # Ordinary Q/A searches with the latest user request. When the user
        # explicitly submits generated search questions, those reviewed
        # questions are the retrieval targets for this turn.
        retrieval_inputs = search_queries if search_queries else [query]
        queries: list[str] = []
        seen_queries: set[str] = set()
        for item in retrieval_inputs:
            clean_item = str(item).strip()
            normalized = clean_item.casefold()
            if clean_item and normalized not in seen_queries:
                seen_queries.add(normalized)
                queries.append(clean_item)
        if config.get("plagiarism_enabled"):
            # Plagiarism mode replaces normal question-based Knowledge retrieval
            # for this turn. The matched pairs themselves become the model's
            # reference context; do not also run retrieve_multi_query().
            try:
                plagiarism_result = self.check_plagiarism_for_chat(
                    documents,
                    library_id=config.get("library_id"),
                    candidate_count=config["candidate_count"],
                    result_count=config["result_count"],
                    use_reranker=config["use_reranker"],
                    maximum_distance=config.get("plagiarism_max_distance", 0.20),
                    minimum_reranker_score=config.get("plagiarism_min_reranker_score", 0.0),
                    cancel_event=cancel_event,
                )
            except Exception:
                logging.getLogger(__name__).exception(
                    "Semantic plagiarism comparison failed for chat %s.", chat_id
                )
                raise

            pair_contexts: list[dict[str, Any]] = []
            for rank, pair in enumerate(plagiarism_result.get("pairs") or [], 1):
                if not isinstance(pair, dict):
                    continue
                left = pair.get("document_1") if isinstance(pair.get("document_1"), dict) else {}
                right = pair.get("document_2") if isinstance(pair.get("document_2"), dict) else {}
                left_name = str(left.get("source") or "Document 1")
                right_name = str(right.get("source") or "Document 2")

                def _page_label(chunk: dict[str, Any]) -> str:
                    start = chunk.get("page_start")
                    end = chunk.get("page_end")
                    if start is None:
                        return ""
                    if end in (None, start):
                        return f", page {start}"
                    return f", pages {start}–{end}"

                score_lines = [
                    f"Cosine similarity: {pair.get('cosine_similarity', 'unknown')}",
                    f"Cosine distance: {pair.get('cosine_distance', 'unknown')}",
                ]
                if pair.get("reranker_score") is not None:
                    score_lines.append(f"Reranker score: {pair['reranker_score']}")
                pair_text = (
                    f"Similarity pair #{rank}\n"
                    f"Comparison scores: {'; '.join(score_lines)}\n\n"
                    f"Document 1: {left_name}{_page_label(left)}; "
                    f"chunk {left.get('chunk_index', 'unknown')}\n"
                    f"Passage from Document 1:\n{str(left.get('text') or '').strip()}\n\n"
                    f"Document 2: {right_name}{_page_label(right)}; "
                    f"chunk {right.get('chunk_index', 'unknown')}\n"
                    f"Passage from Document 2:\n{str(right.get('text') or '').strip()}"
                )
                pair_contexts.append({
                    "source": f"Similarity pair #{rank}: {left_name} ↔ {right_name}",
                    "source_index": rank,
                    "text": pair_text,
                    "context_type": "plagiarism_pair",
                })

            result = {
                "retrieval_id": None,
                "sources": [],
                "chat_sources": pair_contexts,
                "prompt_context": "",
                "plagiarism": plagiarism_result,
                "embedder_load_required": embedder_load_required,
                "retrieval_context": config.get("context"),
                "diagnostics": {
                    "state": "plagiarism_only",
                    "selected_profile_count": len(documents),
                    "embedder_query_count": 0,
                    "vector_candidate_count": int(
                        plagiarism_result.get("candidate_count") or 0
                    ),
                    "source_count": 0,
                    "chat_context_count": len(pair_contexts),
                    "reranker_state": plagiarism_result.get("reranker_state", "not_run"),
                    "plagiarism_state": plagiarism_result.get("state"),
                    "plagiarism_pair_count": int(plagiarism_result.get("pair_count") or 0),
                    "message": (
                        f"Plagiarism Check supplied {len(pair_contexts)} matching pair(s) "
                        "to the model; normal Knowledge retrieval was not needed for this turn."
                    ),
                },
            }
            actual_name = self._active_embedder_display_name()
            if actual_name:
                result["diagnostics"]["embedder_name"] = actual_name
            return result

        # Ordinary Q/A searches run only when Plagiarism Check is OFF.
        result = self.retrieve_multi_query(
            queries, rerank_query=query, library_id=config["library_id"], document_ids=documents,
            candidate_count=config["candidate_count"], result_count=config["result_count"],
            use_reranker=config["use_reranker"], chat_id=chat_id, cancel_event=cancel_event,
        )
        result["embedder_load_required"] = embedder_load_required
        result["retrieval_context"] = config.get("context")
        diagnostics = result.get("diagnostics")
        if isinstance(diagnostics, dict) and int(diagnostics.get("embedder_query_count") or 0) > 0:
            # Report the model that actually produced the query vectors, not a
            # hard-coded/default model name or the model expected before switch.
            actual_name = self._active_embedder_display_name()
            if actual_name:
                diagnostics["embedder_name"] = actual_name
        return result


    def retrieve_for_api(
        self, query: str, payload: dict[str, Any] | None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not payload:
            return {"retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": ""}
        nested = isinstance(payload.get("knowledge"), dict)
        knowledge = payload["knowledge"] if nested else payload
        # Presence of an explicit nested knowledge object opts in unless it
        # explicitly says enabled=false. Direct legacy fields still require
        # use_knowledge=true at the endpoint boundary.
        enabled = knowledge.get("enabled", knowledge.get("use_knowledge", nested))
        if not enabled:
            return {"retrieval_id": None, "sources": [], "chat_sources": [], "prompt_context": ""}
        library_id = str(knowledge.get("library_id") or "default")
        try:
            result_count = max(1, min(1000, int(knowledge.get("result_count", 10))))
            candidate_count = max(result_count, min(1000, max(1, int(knowledge.get("candidate_count", 30)))))
        except (TypeError, ValueError) as exc:
            raise ValueError("Knowledge candidate_count and result_count must be integers.") from exc
        topic_ids = knowledge.get("topic_ids") or []
        document_ids = knowledge.get("document_ids") or []
        if not isinstance(topic_ids, list) or not isinstance(document_ids, list):
            raise ValueError("knowledge.topic_ids and knowledge.document_ids must be arrays.")
        profiles = knowledge.get("profiles") or []
        if not isinstance(profiles, list):
            raise ValueError("knowledge.profiles must be an array.")
        if getattr(self, "registry_enabled", False):
            self.ensure_library_active(library_id)
        documents = self.store.resolve_explicit_documents(library_id, topic_ids, document_ids, profiles)
        search_queries = knowledge.get("queries", knowledge.get("search_queries"))
        if search_queries is not None:
            if (not isinstance(search_queries, list) or not search_queries
                    or len(search_queries) > 3 or not all(isinstance(item, str) and item.strip() for item in search_queries)):
                raise ValueError("knowledge.queries must contain between one and three non-empty strings.")
            return self.retrieve_multi_query(
                search_queries, rerank_query=query, library_id=library_id, document_ids=documents,
                candidate_count=candidate_count, result_count=result_count,
                use_reranker=bool(knowledge.get("use_reranker", True)),
                cancel_event=cancel_event,
            )
        return self.retrieve(query, library_id=library_id, document_ids=documents,
                             candidate_count=candidate_count, result_count=result_count,
                             use_reranker=bool(knowledge.get("use_reranker", True)),
                             cancel_event=cancel_event)
