"""Knowledge retrieval package with a stable service-facing mixin."""

from .candidates import RetrievalCandidatesMixin
from .consolidation import QueryConsolidationMixin
from .context import RetrievalContextMixin
from .overlap import ChunkOverlapMixin
from .plagiarism import PlagiarismComparisonMixin
from .pipeline import RetrievalPipelineMixin


class KnowledgeRetrievalMixin(
    RetrievalPipelineMixin,
    PlagiarismComparisonMixin,
    RetrievalContextMixin,
    ChunkOverlapMixin,
    QueryConsolidationMixin,
    RetrievalCandidatesMixin,
):
    """Public retrieval mixin composed from cohesive retrieval responsibilities."""


__all__ = ["KnowledgeRetrievalMixin"]
