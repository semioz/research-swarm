"""PostgreSQL (pgvector + full-text search) access for the RAG module.

All SQL lives here. The FTS expression must match the GIN expression index created by
migration 0002 exactly (``to_tsvector('english'::regconfig, content)``) or the planner will not
use the index.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any, Protocol

from sqlalchemy import (
    Float,
    Integer,
    String,
    bindparam,
    func,
    literal_column,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.sql.elements import ColumnElement, TextClause

from app.db.session import SessionFactory
from app.integrations.base import IntegrationError
from app.models import Paper, PaperChunk, ProcessingStatus
from app.modules.rag.filters import RetrievalFilters
from app.modules.rag.records import Candidate, ChunkForEmbedding, ChunkRecord

FTS_DOCUMENT = "to_tsvector('english'::regconfig, paper_chunks.content)"
_TS_TERM = re.compile(r"[a-z0-9]+")
_MAX_TS_TERMS = 32


class ChunkStore(Protocol):
    async def chunks_for_embedding(
        self, paper_id: uuid.UUID, chunk_ids: Sequence[uuid.UUID]
    ) -> tuple[str, list[ChunkForEmbedding]]: ...

    async def write_embeddings(
        self, vectors: Sequence[tuple[uuid.UUID, list[float]]], model: str
    ) -> int: ...

    async def vector_candidates(
        self,
        query_vector: list[float],
        *,
        model: str,
        filters: RetrievalFilters,
        paper_ids: Sequence[uuid.UUID] | None,
        limit: int,
    ) -> list[Candidate]: ...

    async def lexical_candidates(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        paper_ids: Sequence[uuid.UUID] | None,
        limit: int,
    ) -> list[Candidate]: ...

    async def load_records(
        self, chunk_ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, ChunkRecord]: ...


def or_tsquery(query: str) -> str | None:
    """Build a safe ``to_tsquery`` input: alphanumeric terms joined with OR.

    OR (not AND, as websearch_to_tsquery does) keeps recall high for natural-language
    questions; ts_rank_cd still ranks chunks matching more terms higher. Only [a-z0-9] reach
    the query, so no tsquery syntax can be injected.
    """
    terms = list(dict.fromkeys(_TS_TERM.findall(query.lower())))[:_MAX_TS_TERMS]
    return " | ".join(terms) if terms else None


def _year_expr() -> ColumnElement[Any]:
    return literal_column(
        "COALESCE(CAST(EXTRACT(YEAR FROM papers.publication_date) AS INTEGER), "
        "CASE WHEN jsonb_typeof(papers.metadata -> 'year') = 'number' "
        "THEN CAST(papers.metadata ->> 'year' AS INTEGER) END)",
        type_=Integer,
    )


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PostgresChunkStore:
    def __init__(
        self, session_factory: SessionFactory, *, ef_search: int = 200, min_chunk_chars: int = 0
    ) -> None:
        self.session_factory = session_factory
        self.ef_search = ef_search
        self.min_chunk_chars = min_chunk_chars
        self._checked_dialect = False

    async def _ensure_postgres(self) -> None:
        if self._checked_dialect:
            return
        async with self.session_factory() as db:
            dialect = db.bind.dialect.name if db.bind is not None else "unknown"
        if dialect != "postgresql":
            raise IntegrationError(
                f"The pgvector retrieval provider requires PostgreSQL (database is {dialect})"
            )
        self._checked_dialect = True

    # --- indexing ---------------------------------------------------------------------------------

    async def chunks_for_embedding(
        self, paper_id: uuid.UUID, chunk_ids: Sequence[uuid.UUID]
    ) -> tuple[str, list[ChunkForEmbedding]]:
        await self._ensure_postgres()
        wanted = list(dict.fromkeys(chunk_ids))
        async with self.session_factory() as db:
            title = await db.scalar(select(Paper.title).where(Paper.id == paper_id))
            if title is None:
                raise IntegrationError("Cannot index chunks: the paper no longer exists")
            rows = (
                await db.execute(
                    select(PaperChunk.id, PaperChunk.content, PaperChunk.chunk_metadata)
                    .where(PaperChunk.paper_id == paper_id, PaperChunk.id.in_(wanted))
                    .order_by(PaperChunk.chunk_index)
                )
            ).all()
        if len(rows) != len(wanted):
            missing = len(wanted) - len(rows)
            raise IntegrationError(
                f"Cannot index chunks: {missing} chunk(s) do not belong to the paper"
            )
        chunks = []
        for chunk_id, content, metadata in rows:
            section = (metadata or {}).get("section")
            chunks.append(
                ChunkForEmbedding(
                    chunk_id=chunk_id,
                    content=content,
                    section=section if isinstance(section, str) and section.strip() else None,
                )
            )
        return title, chunks

    async def write_embeddings(
        self, vectors: Sequence[tuple[uuid.UUID, list[float]]], model: str
    ) -> int:
        if not vectors:
            return 0
        await self._ensure_postgres()
        async with self.session_factory() as db:
            # ORM bulk UPDATE by primary key: one executemany round trip, one transaction.
            await db.execute(
                update(PaperChunk),
                [
                    {"id": chunk_id, "embedding": vector, "embedding_model": model}
                    for chunk_id, vector in vectors
                ],
            )
            await db.commit()
        return len(vectors)

    # --- search -----------------------------------------------------------------------------------

    def _conditions(
        self, filters: RetrievalFilters, paper_ids: Sequence[uuid.UUID] | None
    ) -> list[ColumnElement[bool] | TextClause]:
        conditions: list[ColumnElement[bool] | TextClause] = [
            Paper.processing_status == ProcessingStatus.READY.value
        ]
        if self.min_chunk_chars:
            conditions.append(
                literal_column("char_length(paper_chunks.content)") >= self.min_chunk_chars
            )
        if paper_ids:
            conditions.append(PaperChunk.paper_id.in_(list(paper_ids)))
        if filters.year_from is not None:
            conditions.append(_year_expr() >= filters.year_from)
        if filters.year_to is not None:
            conditions.append(_year_expr() <= filters.year_to)
        if filters.sources:
            conditions.append(Paper.source.in_(list(filters.sources)))
        if filters.categories:
            conditions.append(
                text(
                    "jsonb_exists_any(papers.metadata -> 'categories', :rag_categories)"
                ).bindparams(
                    bindparam("rag_categories", value=list(filters.categories), type_=ARRAY(String))
                )
            )
        if filters.sections:
            section = literal_column("paper_chunks.metadata ->> 'section'", type_=String)
            conditions.append(
                or_(*(section.ilike(f"%{_escape_like(s)}%", escape="\\") for s in filters.sections))
            )
        return conditions

    async def vector_candidates(
        self,
        query_vector: list[float],
        *,
        model: str,
        filters: RetrievalFilters,
        paper_ids: Sequence[uuid.UUID] | None,
        limit: int,
    ) -> list[Candidate]:
        await self._ensure_postgres()
        distance = PaperChunk.embedding.cosine_distance(query_vector)
        stmt = (
            select(PaperChunk.id, distance.label("distance"))
            .join(Paper, Paper.id == PaperChunk.paper_id)
            .where(
                PaperChunk.embedding.is_not(None),
                PaperChunk.embedding_model == model,
                *self._conditions(filters, paper_ids),
            )
            .order_by(distance)
            .limit(limit)
        )
        async with self.session_factory() as db:
            # Transaction-local planner settings: a wider HNSW beam, and iterative index scans
            # (pgvector >= 0.8) so filtered searches still return `limit` rows.
            await db.execute(
                text("SELECT set_config('hnsw.ef_search', :ef, true)"),
                {"ef": str(max(self.ef_search, limit))},
            )
            await db.execute(
                text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            )
            rows = (await db.execute(stmt)).all()
        # relaxed_order may return slightly out-of-order rows.
        ordered = sorted(rows, key=lambda row: row.distance)
        return [Candidate(chunk_id=row.id, score=1.0 - float(row.distance)) for row in ordered]

    async def lexical_candidates(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        paper_ids: Sequence[uuid.UUID] | None,
        limit: int,
    ) -> list[Candidate]:
        tsquery = or_tsquery(query)
        if tsquery is None:
            return []
        await self._ensure_postgres()
        document = literal_column(FTS_DOCUMENT)
        ts_query = func.to_tsquery(literal_column("'english'::regconfig"), bindparam("q", tsquery))
        # Normalisation 32 maps the rank into [0, 1): rank / (rank + 1).
        rank = func.ts_rank_cd(document, ts_query, 32, type_=Float)
        stmt = (
            select(PaperChunk.id, rank.label("rank"))
            .join(Paper, Paper.id == PaperChunk.paper_id)
            .where(document.op("@@")(ts_query), *self._conditions(filters, paper_ids))
            .order_by(rank.desc(), PaperChunk.id)
            .limit(limit)
        )
        async with self.session_factory() as db:
            rows = (await db.execute(stmt)).all()
        return [Candidate(chunk_id=row.id, score=float(row.rank)) for row in rows]

    async def load_records(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, ChunkRecord]:
        if not chunk_ids:
            return {}
        await self._ensure_postgres()
        async with self.session_factory() as db:
            rows = (
                await db.execute(
                    select(PaperChunk, Paper)
                    .join(Paper, Paper.id == PaperChunk.paper_id)
                    .where(PaperChunk.id.in_(list(chunk_ids)))
                )
            ).all()
        records = {}
        for chunk, paper in rows:
            year = paper.publication_date.year if paper.publication_date else None
            meta_year = (paper.paper_metadata or {}).get("year")
            if year is None and isinstance(meta_year, int):
                year = meta_year
            records[chunk.id] = ChunkRecord(
                chunk_id=chunk.id,
                paper_id=paper.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                metadata=dict(chunk.chunk_metadata or {}),
                title=paper.title,
                authors=list(paper.authors or []),
                arxiv_id=paper.arxiv_id,
                doi=paper.doi,
                url=paper.source_url,
                year=year,
            )
        return records
