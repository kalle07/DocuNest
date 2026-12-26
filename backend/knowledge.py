"""Public compatibility facade for knowledge-store and service APIs."""

# KNOWLEDGE_ROOT = APP_DATA_DIR / "knowledge" (defined in knowledge_common.py).
from .knowledge_common import (
    PROJECT_ROOT, KNOWLEDGE_ROOT, SQLITE_PATH, LANCEDB_PATH,
    DEFAULT_EMBEDDER_NAME, DEFAULT_RERANKER_NAME, DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP, MAX_SNIPPET_SIZE, ANN_INDEX_MIN_ROWS, ANN_INDEX_MAX_PARTITIONS,
    PARSER_VERSION, CHUNKER_VERSION, DEFAULT_PARSER_CONFIG,
    KnowledgeJobCancelled, KnowledgeRetrievalCancelled, PARSER_BOOLEAN_OPTIONS,
    _normalise_parser_config, _now, _stable_document_id, _sha256_file,
    _iter_chunks, _count_chunks, _chunks, _normalise_vector,
)
from .knowledge_store import KnowledgeStore
from .knowledge_service import KnowledgeService

__all__ = [
    "KnowledgeStore", "KnowledgeService", "KnowledgeJobCancelled",
    "KnowledgeRetrievalCancelled", "PROJECT_ROOT", "KNOWLEDGE_ROOT",
    "SQLITE_PATH", "LANCEDB_PATH", "DEFAULT_EMBEDDER_NAME",
    "DEFAULT_RERANKER_NAME", "DEFAULT_CHUNK_SIZE", "DEFAULT_OVERLAP",
    "MAX_SNIPPET_SIZE", "ANN_INDEX_MIN_ROWS", "ANN_INDEX_MAX_PARTITIONS", "PARSER_VERSION",
    "CHUNKER_VERSION", "DEFAULT_PARSER_CONFIG", "PARSER_BOOLEAN_OPTIONS",
    "_normalise_parser_config", "_now", "_stable_document_id", "_sha256_file",
    "_iter_chunks", "_count_chunks", "_chunks", "_normalise_vector",
]
