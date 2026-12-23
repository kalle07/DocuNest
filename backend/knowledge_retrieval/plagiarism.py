"""Semantic document-to-document comparison over existing LanceDB vectors."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import heapq
import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..knowledge_common import KnowledgeRetrievalCancelled

_VECTOR_COLUMNS = (
    "chunk_id", "document_id", "index_version", "chunk_index", "text",
    "page_start", "page_end", "char_start", "char_end", "token_count", "vector",
)
_ID_PATTERN = re.compile(r"^[0-9a-fA-F-]{32,36}$")
_WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_MIN_HIGHLIGHT_PHRASE_WORDS = 5


def _matching_phrase_highlights(
    document_1_text: str,
    document_2_text: str,
    *,
    minimum_words: int = _MIN_HIGHLIGHT_PHRASE_WORDS,
) -> dict[str, list[dict[str, int]]]:
    """Return source-text spans for exact matching phrases of at least five words.

    Token offsets preserve each passage's original punctuation and spacing.
    Matching is case-insensitive and ignores punctuation between words.
    SequenceMatcher is configured with autojunk disabled so repeated/common words
    are not silently discarded; short runs are filtered by phrase length instead.
    """
    left_text = str(document_1_text or "")
    right_text = str(document_2_text or "")
    left_tokens = list(_WORD_PATTERN.finditer(left_text))
    right_tokens = list(_WORD_PATTERN.finditer(right_text))
    left_words = [
        match.group(0).casefold().replace("’", "'")
        for match in left_tokens
    ]
    right_words = [
        match.group(0).casefold().replace("’", "'")
        for match in right_tokens
    ]

    left_highlights: list[dict[str, int]] = []
    right_highlights: list[dict[str, int]] = []
    if minimum_words < 1 or not left_words or not right_words:
        return {"document_1": left_highlights, "document_2": right_highlights}

    matcher = SequenceMatcher(None, left_words, right_words, autojunk=False)
    for block in matcher.get_matching_blocks():
        if block.size < minimum_words:
            continue
        left_first = left_tokens[block.a]
        left_last = left_tokens[block.a + block.size - 1]
        right_first = right_tokens[block.b]
        right_last = right_tokens[block.b + block.size - 1]
        left_highlights.append({"start": left_first.start(), "end": left_last.end()})
        right_highlights.append({"start": right_first.start(), "end": right_last.end()})

    return {"document_1": left_highlights, "document_2": right_highlights}


def ensure_plagiarism_phrase_highlights(findings: Any) -> Any:
    """Add phrase ranges to older saved comparison results when missing."""
    if not isinstance(findings, dict) or not isinstance(findings.get("pairs"), list):
        return findings

    needs_highlights = any(
        isinstance(pair, dict)
        and not isinstance(pair.get("phrase_highlights"), dict)
        and isinstance(pair.get("document_1"), dict)
        and isinstance(pair.get("document_2"), dict)
        for pair in findings["pairs"]
    )
    if not needs_highlights:
        return findings

    updated_pairs: list[Any] = []
    for pair in findings["pairs"]:
        if (
            not isinstance(pair, dict)
            or isinstance(pair.get("phrase_highlights"), dict)
        ):
            updated_pairs.append(pair)
            continue
        document_1 = pair.get("document_1")
        document_2 = pair.get("document_2")
        if not isinstance(document_1, dict) or not isinstance(document_2, dict):
            updated_pairs.append(pair)
            continue
        updated_pair = dict(pair)
        updated_pair["phrase_highlights"] = _matching_phrase_highlights(
            str(document_1.get("text") or ""),
            str(document_2.get("text") or ""),
        )
        updated_pairs.append(updated_pair)

    return {**findings, "pairs": updated_pairs}


def _scalar_float(value: Any, *, field_name: str) -> float:
    """Convert a scalar or one-element numeric container into a finite float."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a single numeric value.") from exc
    if array.size != 1:
        raise ValueError(
            f"{field_name} must contain exactly one numeric value; received shape {array.shape}."
        )
    result = float(array.reshape(-1)[0])
    if not np.isfinite(result):
        raise ValueError(f"{field_name} must be finite.")
    return result


def _reranker_score_vector(raw_scores: Any, *, expected_count: int) -> np.ndarray:
    """Normalize common flat/column/batch score shapes to one score per target."""
    try:
        values = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "The reranker returned a non-numeric score structure; "
            f"expected {expected_count} scalar score(s)."
        ) from exc
    if values.size != expected_count:
        raise ValueError(
            "The reranker returned an unexpected number of scores: "
            f"expected {expected_count}, received {values.size}."
        )
    if not np.isfinite(values).all():
        raise ValueError("The reranker returned NaN or infinite scores.")
    return values


def _recover_single_score_from_llama_rank_error(exc: BaseException) -> float | None:
    """Recover a completed one-pair score when llama_cpp fails only at float(list).

    llama-cpp-python 0.4.11 can leave a one-element numeric list in the local
    ``res`` variable and then raise while executing ``float(res)``.  The native
    score is already computed at that point.  Recover only this precise case:
    one input document, no prior scores appended, and one finite numeric value.
    All other failures must continue to propagate to the normal cosine fallback.
    """
    if not isinstance(exc, TypeError):
        return None
    if "float() argument must be a string or a real number, not 'list'" not in str(exc):
        return None

    current = exc.__traceback__
    while current is not None:
        frame = current.tb_frame
        filename = frame.f_code.co_filename.replace("\\", "/")
        if (
            frame.f_code.co_name == "rank"
            and filename.rsplit("/", 1)[-1] == "llama_embedding.py"
        ):
            local_values = frame.f_locals
            documents = local_values.get("documents")
            final_scores = local_values.get("final_scores")
            raw_score = local_values.get("res")
            if not isinstance(documents, (list, tuple)) or len(documents) != 1:
                return None
            if not isinstance(final_scores, list) or final_scores:
                return None
            if not isinstance(raw_score, (list, tuple, np.ndarray)):
                return None
            try:
                return _scalar_float(raw_score, field_name="Native reranker score")
            except ValueError:
                return None
        current = current.tb_next
    return None


class PlagiarismComparisonMixin:
    """Compare all enabled document chunk pairs, then retain configured Top-K."""

    @staticmethod
    def _plagiarism_check_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise KnowledgeRetrievalCancelled("Semantic plagiarism check stopped by user.")

    def _load_plagiarism_document_groups(
        self,
        table: Any,
        documents: list[dict[str, Any]],
        profiles_by_document: dict[str, list[dict[str, Any]]],
        *,
        cancel_event: threading.Event | None,
    ) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Load every selected document's active chunks with one LanceDB scan."""
        clauses: list[str] = []
        profile_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for document in documents:
            document_id = str(document.get("id") or "")
            if not _ID_PATTERN.fullmatch(document_id):
                continue
            versions = sorted({
                str(profile.get("active_index_version") or "")
                for profile in profiles_by_document.get(document_id, [])
                if profile.get("active_index_version")
            })
            versions = [version for version in versions if _ID_PATTERN.fullmatch(version)]
            if not versions:
                continue
            version_filter = " OR ".join(
                f"index_version = '{version}'" for version in versions
            )
            clauses.append(f"(document_id = '{document_id}' AND ({version_filter}))")
            for profile in profiles_by_document.get(document_id, []):
                version = str(profile.get("active_index_version") or "")
                if version in versions:
                    profile_lookup[(document_id, version)] = profile

        if not clauses:
            return []

        self._plagiarism_check_cancel(cancel_event)
        # A single filtered scan avoids rescanning the entire shared vector table
        # once for every selected document. Table.query() is not part of the
        # supported LanceDB Table API across the minimum supported version.
        query = table.search(query_type="scan").where(" OR ".join(clauses))
        select = getattr(query, "select", None)
        if callable(select):
            query = select(list(_VECTOR_COLUMNS))
        raw_rows = query.to_list()

        chunks_by_document: dict[str, list[dict[str, Any]]] = {
            str(document.get("id") or ""): [] for document in documents
        }
        for row in raw_rows:
            self._plagiarism_check_cancel(cancel_event)
            if not isinstance(row, dict):
                continue
            document_id = str(row.get("document_id") or "")
            version = str(row.get("index_version") or "")
            profile = profile_lookup.get((document_id, version))
            if profile is None:
                continue
            vector = np.asarray(row.get("vector"), dtype=np.float32).reshape(-1)
            if vector.size == 0 or not np.isfinite(vector).all():
                continue
            norm = _scalar_float(np.linalg.norm(vector), field_name="Embedding vector norm")
            if norm <= 0.0:
                continue
            normalized = vector / norm
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            chunks_by_document.setdefault(document_id, []).append({
                "chunk_id": str(row.get("chunk_id") or ""),
                "document_id": document_id,
                "index_version": version,
                "chunk_index": row.get("chunk_index"),
                "text": text,
                "page_start": row.get("page_start"),
                "page_end": row.get("page_end"),
                "char_start": row.get("char_start"),
                "char_end": row.get("char_end"),
                "token_count": row.get("token_count"),
                "chunk_size": profile.get("chunk_size"),
                "chunk_overlap": profile.get("chunk_overlap"),
                "chunker_version": profile.get("chunker_version"),
                "vector": normalized,
            })

        result: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for document in documents:
            document_id = str(document.get("id") or "")
            chunks = chunks_by_document.get(document_id, [])
            chunks.sort(key=lambda item: (
                str(item.get("index_version") or ""),
                int(item.get("chunk_index") or 0),
                str(item.get("chunk_id") or ""),
            ))
            if chunks:
                result.append((document, chunks))
        return result

    def _collect_plagiarism_candidates(
        self,
        document_groups: list[tuple[dict[str, Any], list[dict[str, Any]]]],
        *,
        candidate_count: int,
        maximum_distance: float,
        cancel_event: threading.Event | None,
        block_rows: int = 128,
        block_columns: int = 2048,
    ) -> list[dict[str, Any]]:
        """Compare every chunk pair in bounded NumPy blocks; retain global Top-K."""
        heap: list[tuple[float, int, dict[str, Any]]] = []
        serial = 0
        # Build one contiguous NumPy matrix per document. Reuse it for every
        # document-pair comparison instead of repeatedly stacking the vectors.
        vector_matrices: list[np.ndarray] = []
        for _document, chunks in document_groups:
            if chunks:
                matrix = np.stack([item.pop("vector") for item in chunks]).astype(
                    np.float32, copy=False
                )
            else:
                matrix = np.empty((0, 0), dtype=np.float32)
            vector_matrices.append(matrix)

        for left_doc_index, (left_doc, left_chunks) in enumerate(document_groups):
            left_vectors = vector_matrices[left_doc_index]
            for right_doc_index in range(left_doc_index + 1, len(document_groups)):
                right_doc, right_chunks = document_groups[right_doc_index]
                right_vectors = vector_matrices[right_doc_index]
                self._plagiarism_check_cancel(cancel_event)
                if not left_chunks or not right_chunks:
                    continue
                if left_vectors.shape[1] != right_vectors.shape[1]:
                    raise RuntimeError(
                        "Selected document vectors have different dimensions. Re-embed them with the same embedder."
                    )

                for left_start in range(0, left_vectors.shape[0], block_rows):
                    self._plagiarism_check_cancel(cancel_event)
                    left_end = min(left_start + block_rows, left_vectors.shape[0])
                    left_block = left_vectors[left_start:left_end]
                    for right_start in range(0, right_vectors.shape[0], block_columns):
                        self._plagiarism_check_cancel(cancel_event)
                        right_end = min(right_start + block_columns, right_vectors.shape[0])
                        similarities = left_block @ right_vectors[right_start:right_end].T
                        np.clip(similarities, -1.0, 1.0, out=similarities)
                        distances = 1.0 - similarities
                        valid_rows, valid_columns = np.nonzero(distances <= maximum_distance)
                        if not valid_rows.size:
                            continue
                        valid_scores = similarities[valid_rows, valid_columns]
                        if valid_scores.size > candidate_count:
                            selected = np.argpartition(valid_scores, -candidate_count)[-candidate_count:]
                            valid_rows = valid_rows[selected]
                            valid_columns = valid_columns[selected]
                            valid_scores = valid_scores[selected]

                        for row_offset, column_offset, similarity in zip(
                            valid_rows.tolist(), valid_columns.tolist(), valid_scores.tolist()
                        ):
                            left_index = left_start + int(row_offset)
                            right_index = right_start + int(column_offset)
                            similarity_value = _scalar_float(
                                similarity, field_name="Cosine similarity"
                            )
                            distance = max(0.0, min(2.0, 1.0 - similarity_value))
                            candidate = {
                                "document_1": left_doc,
                                "document_2": right_doc,
                                "chunk_1": left_chunks[left_index],
                                "chunk_2": right_chunks[right_index],
                                "cosine_similarity": similarity_value,
                                "cosine_distance": distance,
                            }
                            serial += 1
                            heap_item = (similarity_value, serial, candidate)
                            if len(heap) < candidate_count:
                                heapq.heappush(heap, heap_item)
                            elif heap_item[0] > heap[0][0]:
                                heapq.heapreplace(heap, heap_item)

        heap.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in heap]

    def _rerank_plagiarism_candidates(
        self,
        candidates: list[dict[str, Any]],
        *,
        cancel_event: threading.Event | None,
    ) -> None:
        """Score each candidate pair once with the loaded reranker."""
        if self.reranker is None:
            raise RuntimeError("The reranker is not loaded.")

        for candidate in candidates:
            self._plagiarism_check_cancel(cancel_event)
            source_text = str(candidate["chunk_1"].get("text") or "")
            target_text = str(candidate["chunk_2"].get("text") or "")
            if not source_text or not target_text:
                raise ValueError("A plagiarism candidate contains an empty passage.")

            try:
                with self.reranker_lock:
                    if self.reranker is None:
                        raise RuntimeError(
                            "The reranker was unloaded during plagiarism scoring."
                        )
                    raw_scores = self.reranker.rank(source_text, [target_text])
            except TypeError as exc:
                recovered_score = _recover_single_score_from_llama_rank_error(exc)
                if recovered_score is None:
                    raise
                # llama-cpp-python may compute the native score successfully,
                # then fail while converting a one-element list with float().
                # Recover only that proven single finite value; preserve its sign.
                raw_scores = [recovered_score]

            score_values = _reranker_score_vector(raw_scores, expected_count=1)
            candidate["reranker_score"] = _scalar_float(
                score_values[0], field_name="Reranker score"
            )

    @staticmethod
    def _plagiarism_ranges_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
        """Return true when two source ranges overlap by more than 80% of the smaller."""
        try:
            left_start = int(left["char_start"])
            left_end = int(left["char_end"])
            right_start = int(right["char_start"])
            right_end = int(right["char_end"])
        except (KeyError, TypeError, ValueError):
            return False
        left_length = left_end - left_start
        right_length = right_end - right_start
        if left_length <= 0 or right_length <= 0:
            return False
        intersection = max(0, min(left_end, right_end) - max(left_start, right_start))
        return intersection / min(left_length, right_length) > 0.80

    @classmethod
    def _deduplicate_plagiarism_pairs(
        cls, candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Collapse repeated matches caused by overlapping chunks in both documents."""
        retained: list[dict[str, Any]] = []
        for candidate in candidates:
            is_duplicate = False
            left_id = str(candidate["document_1"].get("id") or "")
            right_id = str(candidate["document_2"].get("id") or "")
            for previous in retained:
                if (
                    str(previous["document_1"].get("id") or "") != left_id
                    or str(previous["document_2"].get("id") or "") != right_id
                ):
                    continue
                if (
                    cls._plagiarism_ranges_overlap(candidate["chunk_1"], previous["chunk_1"])
                    and cls._plagiarism_ranges_overlap(candidate["chunk_2"], previous["chunk_2"])
                ):
                    is_duplicate = True
                    break
            if not is_duplicate:
                retained.append(candidate)
        return retained

    @staticmethod
    def _plagiarism_public_chunk(document: dict[str, Any], chunk: dict[str, Any]) -> dict[str, Any]:
        return {
            "document_id": str(document.get("id") or ""),
            "source": Path(str(document.get("source_path") or "Unknown source")).name,
            "chunk_id": chunk.get("chunk_id"),
            "index_version": chunk.get("index_version"),
            "chunk_index": chunk.get("chunk_index"),
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "char_start": chunk.get("char_start"),
            "char_end": chunk.get("char_end"),
            "chunk_size": chunk.get("chunk_size"),
            "text": chunk.get("text") or "",
        }

    def check_plagiarism_for_chat(
        self,
        documents: list[dict[str, Any]],
        *,
        library_id: str | None = None,
        candidate_count: int,
        result_count: int,
        use_reranker: bool,
        maximum_distance: float,
        minimum_reranker_score: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Compare selected documents without re-embedding or writing result caches."""
        unique_documents: dict[str, dict[str, Any]] = {}
        profiles_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for document in documents:
            document_id = str(document.get("id") or "")
            if document_id:
                unique_documents.setdefault(document_id, {"id": document_id, **document})
                profiles_by_document[document_id].append(document)
        if len(unique_documents) < 2:
            return {
                "state": "requires_two_documents", "pairs": [], "pair_count": 0,
                "used_reranker": False, "reranker_state": "not_run",
            }

        candidate_count = max(1, min(1000, int(candidate_count)))
        result_count = max(1, min(candidate_count, int(result_count)))
        maximum_distance = max(
            0.0, min(2.0, _scalar_float(maximum_distance, field_name="Maximum cosine distance"))
        )
        minimum_reranker_score = max(
            -100.0, min(100.0, _scalar_float(
                minimum_reranker_score, field_name="Minimum reranker score"
            ))
        )
        if use_reranker and self.reranker is None:
            try:
                self.ensure_reranker_loaded()
            except Exception:
                logging.getLogger(__name__).exception(
                    "Could not reload the saved reranker; plagiarism comparison will use cosine ranking."
                )
        reranker_used = bool(use_reranker and self.reranker is not None)
        effective_candidate_count = candidate_count if reranker_used else result_count

        docs_by_id = profiles_by_document
        ordered_documents = list(unique_documents.values())
        document_groups: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

        with self.library_switch_lock:
            self._plagiarism_check_cancel(cancel_event)
            if getattr(self, "registry_enabled", False) and library_id:
                # Resolve the selected library again while holding the same lock
                # as the vector read. Another chat may have switched libraries
                # after retrieve_for_chat's initial activation.
                self.ensure_library_active(str(library_id))
            if self.embedder is None:
                raise RuntimeError(
                    "Activate a library with a registered embedder before checking document similarity."
                )
            _db, table = self._vector_db()
            with self.vector_access_lock.read_lock():
                document_groups = self._load_plagiarism_document_groups(
                    table, ordered_documents, docs_by_id, cancel_event=cancel_event,
                )

                if len(document_groups) < 2:
                    return {
                        "state": "no_indexed_chunks", "pairs": [], "pair_count": 0,
                        "used_reranker": False, "reranker_state": "not_run",
                    }
                candidate_pairs = self._collect_plagiarism_candidates(
                    document_groups, candidate_count=effective_candidate_count,
                    maximum_distance=maximum_distance, cancel_event=cancel_event,
                )

            self._plagiarism_check_cancel(cancel_event)
            if reranker_used and candidate_pairs:
                # Prevent a concurrent Unload Models operation from detaching the
                # native reranker while candidate pairs are scored one at a time.
                try:
                    with self.reranker_lock:
                        if self.reranker is None:
                            reranker_used = False
                        else:
                            self._rerank_plagiarism_candidates(
                                candidate_pairs, cancel_event=cancel_event
                            )
                except KnowledgeRetrievalCancelled:
                    raise
                except Exception as exc:
                    # Reranking is optional. A malformed native score result or
                    # model-side conversion failure must not abort normal chat or
                    # hide the valid cosine comparison results. Record the full
                    # traceback and continue with cosine ranking.
                    logging.getLogger(__name__).exception(
                        "Plagiarism reranking failed; falling back to cosine ranking."
                    )
                    reranker_used = False
                    reranker_failure = f"{type(exc).__name__}: {exc}"
                    for pair in candidate_pairs:
                        pair.pop("reranker_score", None)
                else:
                    reranker_failure = None
            else:
                reranker_failure = None

        if not reranker_used:
            # Match ordinary RAG: without a usable reranker, the final Top K is
            # taken directly from cosine ranking; Embedder Top K is not expanded.
            candidate_pairs = candidate_pairs[:result_count]

        # Preserve the embedding rank before an optional reranker changes order.
        for embedding_rank, pair in enumerate(candidate_pairs, start=1):
            pair["embedder_rank"] = embedding_rank

        if reranker_used:
            candidate_pairs = [
                pair for pair in candidate_pairs
                if pair.get("reranker_score") is not None
                and float(pair["reranker_score"]) >= minimum_reranker_score
            ]
            candidate_pairs.sort(key=lambda pair: (
                -float(pair.get("reranker_score", float("-inf"))),
                float(pair.get("cosine_distance", float("inf"))),
            ))
        else:
            candidate_pairs.sort(key=lambda pair: (
                float(pair.get("cosine_distance", float("inf"))),
                -float(pair.get("cosine_similarity", float("-inf"))),
            ))

        candidate_pairs = self._deduplicate_plagiarism_pairs(candidate_pairs)
        final_pairs: list[dict[str, Any]] = []
        for rank, pair in enumerate(candidate_pairs[:result_count], start=1):
            self._plagiarism_check_cancel(cancel_event)
            document_1 = self._plagiarism_public_chunk(
                pair["document_1"], pair["chunk_1"]
            )
            document_2 = self._plagiarism_public_chunk(
                pair["document_2"], pair["chunk_2"]
            )
            record = {
                "rank": rank,
                "embedder_rank": int(pair.get("embedder_rank", rank)),
                "document_1": document_1,
                "document_2": document_2,
                "phrase_highlights": _matching_phrase_highlights(
                    document_1["text"], document_2["text"]
                ),
                "cosine_similarity": round(float(pair["cosine_similarity"]), 6),
                "cosine_distance": round(float(pair["cosine_distance"]), 6),
            }
            if reranker_used:
                record["reranker_score"] = round(float(pair["reranker_score"]), 6)
                record["reranker_rank"] = rank
            final_pairs.append(record)

        return {
            "state": "matches_found" if final_pairs else "no_matches",
            "pairs": final_pairs,
            "pair_count": len(final_pairs),
            "candidate_count": len(candidate_pairs),
            "configured_candidate_count": effective_candidate_count,
            "selected_document_count": len(unique_documents),
            "indexed_document_count": len(document_groups),
            "used_reranker": reranker_used,
            "reranker_state": (
                "used" if reranker_used else (
                    "failed_cosine_fallback" if reranker_failure else
                    ("not_loaded" if use_reranker else "disabled")
                )
            ),
            "reranker_warning": reranker_failure,
            "minimum_reranker_score_applied": reranker_used,
            "maximum_distance": maximum_distance,
            "minimum_reranker_score": minimum_reranker_score if reranker_used else None,
        }
