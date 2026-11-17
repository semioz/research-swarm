"""Contract for the Data Pipeline module (Developer 2: arXiv / Semantic Scholar / PDF parsing).

The pipeline NEVER touches the database. It returns plain data and the backend persists it:
  * ``search``            -> discovery only, nothing is stored
  * ``fetch_and_process`` -> metadata + text chunks; backend stores Paper + PaperChunk rows,
                             then asks the RetrievalService to index the chunks.
"""

from __future__ import annotations

from abc import abstractmethod
from datetime import date
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from app.integrations.base import DisabledMixin, IntegrationService

SearchSource = Literal["arxiv", "semantic_scholar"]


class PaperReference(BaseModel):
    """Identifies one paper. At least one identifier is required."""

    arxiv_id: str | None = Field(default=None, max_length=64, examples=["2402.03300"])
    doi: str | None = Field(default=None, max_length=255, examples=["10.48550/arXiv.2402.03300"])
    semantic_scholar_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _require_identifier(self) -> PaperReference:
        for name in ("arxiv_id", "doi", "semantic_scholar_id"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.strip() or None)
        if not (self.arxiv_id or self.doi or self.semantic_scholar_id):
            raise ValueError("Provide at least one of arxiv_id, doi, semantic_scholar_id")
        return self

    def display_id(self) -> str:
        if self.arxiv_id:
            return f"arXiv:{self.arxiv_id}"
        if self.doi:
            return f"doi:{self.doi}"
        return f"s2:{self.semantic_scholar_id}"


class PaperSearchQuery(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    sources: list[SearchSource] = Field(default_factory=lambda: ["arxiv", "semantic_scholar"])
    limit: int = Field(default=10, ge=1, le=50)
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)


class DiscoveredPaper(BaseModel):
    """Paper metadata as returned by arXiv / Semantic Scholar (or the mock)."""

    title: str
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_date: date | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    semantic_scholar_id: str | None = None
    source_url: str | None = None
    pdf_url: str | None = None
    source: Literal["arxiv", "semantic_scholar", "manual", "mock"] = "arxiv"
    citation_count: int | None = None
    score: float | None = Field(default=None, description="Relevance score, if available")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="venue, categories, fields_of_study, ..."
    )


class ChunkData(BaseModel):
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="section, page, char_start, char_end, token_count, ..."
    )


class ProcessedPaper(BaseModel):
    paper: DiscoveredPaper
    chunks: list[ChunkData]


class PaperPipelineService(IntegrationService):
    kind: ClassVar[str] = "paper_pipeline"

    @abstractmethod
    async def search(self, query: PaperSearchQuery) -> list[DiscoveredPaper]:
        """Discover papers on external sources. Must not write to the database."""

    @abstractmethod
    async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper:
        """Fetch metadata + PDF, parse and chunk it. Raise IntegrationError on upstream failure
        and app.core.errors.NotFoundError if the paper does not exist."""


class DisabledPaperPipelineService(DisabledMixin, PaperPipelineService):
    async def search(self, query: PaperSearchQuery) -> list[DiscoveredPaper]:
        raise self._unavailable()

    async def fetch_and_process(self, ref: PaperReference) -> ProcessedPaper:
        raise self._unavailable()
