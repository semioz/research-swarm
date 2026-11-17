from __future__ import annotations

import uuid
from datetime import date
from enum import StrEnum
from typing import Any

from sqlalchemy import CheckConstraint, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import (
    Base,
    CreatedAtMixin,
    EmbeddingType,
    JSONType,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class ProcessingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class PaperSource(StrEnum):
    ARXIV = "arxiv"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    MANUAL = "manual"
    MOCK = "mock"


def _in(values: type[StrEnum]) -> str:
    return ", ".join(f"'{v.value}'" for v in values)


class Paper(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Shared paper library (not per-user). Owned by the Data Pipeline module's output."""

    __tablename__ = "papers"
    __table_args__ = (
        CheckConstraint(
            f"processing_status IN ({_in(ProcessingStatus)})", name="processing_status"
        ),
        CheckConstraint(f"source IN ({_in(PaperSource)})", name="source"),
        Index("ix_papers_processing_status", "processing_status"),
        Index("ix_papers_publication_date", "publication_date"),
    )

    arxiv_id: Mapped[str | None] = mapped_column(String(64), unique=True)
    doi: Mapped[str | None] = mapped_column(String(255), unique=True)
    semantic_scholar_id: Mapped[str | None] = mapped_column(String(64), unique=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    publication_date: Mapped[date | None]
    source_url: Mapped[str | None] = mapped_column(Text)
    pdf_url: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(32), default=PaperSource.ARXIV, nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(16), default=ProcessingStatus.PENDING, nullable=False
    )
    processing_error: Mapped[str | None] = mapped_column(Text)
    # Free-form extras from the pipeline (venue, categories, citation_count, ...).
    # Python attribute differs from the column name because `metadata` is reserved by SQLAlchemy.
    paper_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONType, default=dict, nullable=False
    )

    chunks: Mapped[list[PaperChunk]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PaperChunk.chunk_index",
    )


class PaperChunk(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "paper_chunks"
    __table_args__ = (UniqueConstraint("paper_id", "chunk_index"),)

    paper_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # section, page, char offsets, token_count, ... (set by the Data Pipeline module)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONType, default=dict, nullable=False
    )
    # Written by the RAG module. Dimension intentionally not fixed yet.
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingType)
    embedding_model: Mapped[str | None] = mapped_column(String(128))

    paper: Mapped[Paper] = relationship(back_populates="chunks")
