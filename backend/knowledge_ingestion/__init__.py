"""Knowledge ingestion package with a backward-compatible public mixin."""

from .conversion import IngestionConversionMixin
from .indexing import IngestionIndexingMixin
from .jobs import IngestionJobsMixin
from .pipeline import IngestionPipelineMixin
from .planning import IngestionPlanningMixin
from .workers import IngestionWorkersMixin


class KnowledgeIngestionMixin(
    IngestionConversionMixin,
    IngestionIndexingMixin,
    IngestionPlanningMixin,
    IngestionJobsMixin,
    IngestionWorkersMixin,
    IngestionPipelineMixin,
):
    """Compatibility mixin composed from cohesive ingestion responsibilities."""


__all__ = ["KnowledgeIngestionMixin"]
