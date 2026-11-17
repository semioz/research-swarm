"""Contract for the RAG module (Developer 3: embeddings, pgvector search, hybrid, reranking).

The backend has already committed the chunk rows (table ``paper_chunks``) before calling
``index_chunks``. The RAG implementation computes embeddings and writes them to
``paper_chunks.embedding`` / ``paper_chunks.embedding_model`` using
``self.context.session_factory()`` (an async SQLAlchemy session factory).
"""

from __future__ import annotations

import uuid
from abc import abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from app.integrations.base import DisabledMixin, IntegrationService
from app.schemas.common import Citation


class ChunkToIndex(BaseModel):
    chunk_id: uuid.UUID
    chunk_index: int
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexRequest(BaseModel):
    paper_id: uuid.UUID
    chunks: list[ChunkToIndex]


class IndexResult(BaseModel):
    paper_id: uuid.UUID
    indexed_count: int = Field(ge=0)
    embedding_model: str | None = None


class RetrievalQuery(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=50)
    paper_ids: list[uuid.UUID] | None = Field(
        default=None, description="Restrict search to these papers"
    )
    min_score: float | None = None
    filters: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    chunk_index: int
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    citation: Citation


class RetrievalService(IntegrationService):
    kind: ClassVar[str] = "retrieval"

    @abstractmethod
    async def index_chunks(self, request: IndexRequest) -> IndexResult:
        """Embed and store vectors for the given (already persisted) chunks."""

    @abstractmethod
    async def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]:
        """Return the most relevant chunks, best first, with citation metadata."""


class DisabledRetrievalService(DisabledMixin, RetrievalService):
    async def index_chunks(self, request: IndexRequest) -> IndexResult:
        raise self._unavailable()

    async def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]:
        raise self._unavailable()
