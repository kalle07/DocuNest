"""Request schemas for the knowledge API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

from ..knowledge_common import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, MAX_SNIPPET_SIZE


class KnowledgeModelRequest(BaseModel):
    """Load an embedding or reranking GGUF independently of the chat model."""

    model_path: str = Field(min_length=1, max_length=4096)
    n_gpu_layers: int = Field(default=-1, ge=-1, le=4096)
    embedding_config: dict[str, Any] | None = None


class KnowledgeEmbedderRegisterRequest(BaseModel):
    """Register a GGUF and its vector-affecting configuration without loading it."""

    model_path: str = Field(min_length=1, max_length=4096)
    embedding_config: dict[str, Any] | None = None


class KnowledgeEmbedderUnregisterRequest(BaseModel):
    """Explicit destructive confirmation for an embedder's entire profile database."""

    confirm: bool = False
    confirmation_token: str | None = Field(default=None, min_length=64, max_length=64)


class KnowledgeLibraryActivateRequest(BaseModel):
    """Activate the embedder and vector database assigned to one library."""

    n_gpu_layers: int | None = Field(default=None, ge=-1, le=4096)


class KnowledgeLibraryEmbedderAssignmentRequest(BaseModel):
    """Assign a registered embedder to an empty, unassigned starter library."""

    embedder_id: str = Field(min_length=64, max_length=64)


class KnowledgeLibraryCreateFromSelectionRequest(BaseModel):
    """Create a library by selectively copying source themes/files and re-embedding them."""

    name: str = Field(min_length=1, max_length=100)
    target_embedder_id: str = Field(min_length=64, max_length=64)
    source_library_id: str | None = Field(default=None, max_length=128)
    topic_ids: list[str] = Field(default_factory=list, max_length=1000)
    document_ids: list[str] = Field(default_factory=list, max_length=500)
    new_file_paths: list[str] = Field(default_factory=list, max_length=500)
    new_topic_names: list[str] = Field(default_factory=list, max_length=500)


class KnowledgeGarbageCollectionRequest(BaseModel):
    """Explicit confirmation gate for removing orphaned local metadata."""

    confirm: bool = False
    confirmation_token: str | None = Field(default=None, min_length=64, max_length=64)


class KnowledgeMaintenanceRequest(BaseModel):
    """LanceDB compaction, version cleanup, and ANN-index maintenance options."""

    rebuild_index: bool = False
    cleanup_older_than_days: int = Field(default=7, ge=1, le=3650)


class KnowledgeIngestRequest(BaseModel):
    """Queue local PDF/TXT files for one explicit processing mode."""

    paths: list[str] = Field(min_length=1, max_length=500)
    library_id: str = Field(default="default", min_length=1, max_length=128)
    topic_id: str | None = Field(default=None, max_length=128)
    mode: str = Field(default="parse_and_embed", pattern="^(parse_and_embed|parse|embed)$")
    exclude_paths: list[str] = Field(default_factory=list, max_length=500)
    parser_config: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, ge=1, le=MAX_SNIPPET_SIZE)
    chunk_overlap: int = Field(default=DEFAULT_OVERLAP, ge=0, le=MAX_SNIPPET_SIZE - 1)

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "KnowledgeIngestRequest":
        """Reject overlap settings that cannot produce forward progress."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        return self


class KnowledgeRefreshAllRequest(BaseModel):
    """Refresh every source indexed by the selected library's assigned embedder."""

    parser_config: dict[str, Any] = Field(default_factory=dict)


class KnowledgeImportRenameRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    name: str = Field(min_length=1, max_length=240)


class KnowledgeIngestionDuplicateDecision(BaseModel):
    """Resolve one same-name conflict before parsing or embedding."""

    incoming_path: str = Field(min_length=1, max_length=4096)
    existing_path: str = Field(min_length=1, max_length=4096)
    topic_id: str | None = Field(default=None, max_length=128)
    action: Literal["copy", "overwrite"]


class KnowledgeIngestionDuplicateResolveRequest(BaseModel):
    """Apply explicit copy/overwrite decisions to ingestion filename conflicts."""

    library_id: str = Field(min_length=1, max_length=128)
    mode: Literal["parse", "embed", "parse_and_embed"]
    decisions: list[KnowledgeIngestionDuplicateDecision] = Field(min_length=1, max_length=500)


class KnowledgeScanRequest(BaseModel):
    """Scan selected local files/folders for a PDF/TXT work queue."""

    paths: list[str] = Field(min_length=1, max_length=500)


class KnowledgeImportRequest(BaseModel):
    """Stage local PDF/TXT sources and ask for duplicate decisions when needed."""

    paths: list[str] = Field(min_length=1, max_length=500)


class KnowledgeImportResolveRequest(BaseModel):
    """Apply one overwrite/copy choice per duplicate SHA group in a staged batch."""

    batch_id: str = Field(min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")
    choices: dict[str, str] = Field(default_factory=dict)


class KnowledgeLocalImportRequest(BaseModel):
    """Accept local PDF/TXT file or directory paths from the native helper."""

    paths: list[str] = Field(min_length=1, max_length=500)


class KnowledgeHelperImportAckRequest(BaseModel):
    """Acknowledge one file-manager import after browser-side processing."""

    request_id: str = Field(min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")


class KnowledgeLibraryRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    embedder_id: str | None = Field(default=None, min_length=64, max_length=64)
    n_gpu_layers: int | None = Field(default=None, ge=-1, le=4096)


class KnowledgeTopicRequest(BaseModel):
    library_id: str = Field(default="default", min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=100)
    parent_topic_id: str | None = Field(default=None, max_length=128)


class KnowledgeRenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class KnowledgeTopicsDeleteRequest(BaseModel):
    library_id: str = Field(min_length=1, max_length=128)
    topic_ids: list[str] = Field(min_length=1, max_length=1000)


class KnowledgeTopicTransferRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=128)
    target_parent_id: str | None = Field(default=None, max_length=128)
    insert_before_topic_id: str | None = Field(default=None, max_length=128)
    copy_item: bool = False


class KnowledgeDocumentTransferRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=128)
    library_id: str = Field(default="default", min_length=1, max_length=128)
    target_topic_id: str | None = Field(default=None, max_length=128)
    source_topic_id: str | None = Field(default=None, max_length=128)
    insert_before_document_id: str | None = Field(default=None, max_length=128)
    copy_item: bool = False


class KnowledgeChatSettingsRequest(BaseModel):
    library_id: str = Field(default="default", min_length=1, max_length=128)
    enabled: bool = False
    use_reranker: bool = True
    candidate_count: int = Field(default=30, ge=1, le=1000)
    result_count: int = Field(default=10, ge=1, le=1000)
    plagiarism_enabled: bool = False
    plagiarism_max_distance: float = Field(default=0.20, ge=0.0, le=2.0)
    plagiarism_min_reranker_score: float = Field(default=0.0, ge=-100.0, le=100.0)
    selection: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)
    profiles: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)
