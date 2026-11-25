"""Plain data records passed between the store, the service and the citation helpers."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChunkRecord:
    """A chunk joined with the paper fields needed for reranking and citations."""

    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    title: str
    authors: list[str] = field(default_factory=list)
    arxiv_id: str | None = None
    doi: str | None = None
    url: str | None = None
    year: int | None = None

    @property
    def section(self) -> str | None:
        value = self.metadata.get("section")
        return value if isinstance(value, str) and value.strip() else None


@dataclass(frozen=True)
class ChunkForEmbedding:
    chunk_id: uuid.UUID
    content: str
    section: str | None


@dataclass(frozen=True)
class Candidate:
    """A ranked hit from one retriever. ``score``: cosine similarity or ts_rank_cd."""

    chunk_id: uuid.UUID
    score: float
