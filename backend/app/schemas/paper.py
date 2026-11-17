from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field

from app.integrations.paper_pipeline.base import DiscoveredPaper, PaperReference, PaperSearchQuery
from app.integrations.retrieval.base import RetrievalQuery, RetrievedChunk
from app.schemas.common import ORMModel, ProviderInfo
from app.schemas.research import JobOut

ProcessingStatusLiteral = Literal["pending", "processing", "ready", "failed"]


class PaperOut(ORMModel):
    id: uuid.UUID
    arxiv_id: str | None
    doi: str | None
    semantic_scholar_id: str | None
    title: str
    abstract: str | None
    authors: list[str]
    publication_date: date | None
    source_url: str | None
    pdf_url: str | None
    source: str
    processing_status: ProcessingStatusLiteral
    processing_error: str | None
    metadata: dict[str, Any] = Field(
        default_factory=dict, validation_alias=AliasChoices("paper_metadata", "metadata")
    )
    created_at: datetime
    updated_at: datetime


class PaperDetail(PaperOut):
    chunk_count: int
    embedded_chunk_count: int


class ChunkOut(ORMModel):
    id: uuid.UUID
    paper_id: uuid.UUID
    chunk_index: int
    content: str
    metadata: dict[str, Any] = Field(
        default_factory=dict, validation_alias=AliasChoices("chunk_metadata", "metadata")
    )
    embedding_model: str | None
    has_embedding: bool = False


# --- Search (external discovery) -------------------------------------------------------------

PaperSearchRequest = PaperSearchQuery


class PaperSearchResult(DiscoveredPaper):
    paper_id: uuid.UUID | None = Field(
        default=None, description="Set when this paper already exists in the library"
    )
    processing_status: ProcessingStatusLiteral | None = None


class PaperSearchResponse(BaseModel):
    query: str
    items: list[PaperSearchResult]
    total: int
    provider: ProviderInfo


# --- Ingestion ---------------------------------------------------------------------------------


class PaperIngestRequest(BaseModel):
    papers: list[PaperReference] = Field(min_length=1, max_length=20)
    force: bool = Field(default=False, description="Re-process papers that are already ready")


class IngestItem(BaseModel):
    reference: PaperReference
    paper_id: uuid.UUID
    action: Literal["queued", "skipped"]
    reason: str | None = None


class PaperIngestResponse(BaseModel):
    job: JobOut
    items: list[IngestItem]
    provider: ProviderInfo


# --- Retrieval (RAG) ---------------------------------------------------------------------------

RetrievalSearchRequest = RetrievalQuery


class RetrievalSearchResponse(BaseModel):
    query: str
    items: list[RetrievedChunk]
    provider: ProviderInfo
