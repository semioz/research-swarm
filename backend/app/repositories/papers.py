from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.integrations.paper_pipeline.base import ChunkData, DiscoveredPaper, PaperReference
from app.models import Paper, PaperChunk


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PaperRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get(self, paper_id: uuid.UUID) -> Paper | None:
        return await self.db.get(Paper, paper_id)

    async def list(
        self,
        *,
        q: str | None,
        status: str | None,
        offset: int,
        limit: int,
    ) -> tuple[Sequence[Paper], int]:
        filters = []
        if q:
            pattern = f"%{_escape_like(q.lower())}%"
            filters.append(
                or_(
                    func.lower(Paper.title).like(pattern, escape="\\"),
                    func.lower(func.coalesce(Paper.abstract, "")).like(pattern, escape="\\"),
                )
            )
        if status:
            filters.append(Paper.processing_status == status)

        total = await self.db.scalar(select(func.count()).select_from(Paper).where(*filters))
        rows = await self.db.scalars(
            select(Paper)
            .where(*filters)
            .order_by(Paper.created_at.desc(), Paper.id)
            .offset(offset)
            .limit(limit)
        )
        return rows.all(), int(total or 0)

    async def chunk_counts(self, paper_id: uuid.UUID) -> tuple[int, int]:
        row = (
            await self.db.execute(
                select(func.count(PaperChunk.id), func.count(PaperChunk.embedding)).where(
                    PaperChunk.paper_id == paper_id
                )
            )
        ).one()
        return int(row[0]), int(row[1])

    async def list_chunks(
        self, paper_id: uuid.UUID, *, offset: int, limit: int
    ) -> tuple[Sequence[PaperChunk], int]:
        total = await self.db.scalar(
            select(func.count()).select_from(PaperChunk).where(PaperChunk.paper_id == paper_id)
        )
        rows = await self.db.scalars(
            select(PaperChunk)
            .where(PaperChunk.paper_id == paper_id)
            .order_by(PaperChunk.chunk_index)
            .offset(offset)
            .limit(limit)
        )
        return rows.all(), int(total or 0)

    async def find_by_reference(self, ref: PaperReference | DiscoveredPaper) -> Paper | None:
        conditions = []
        if ref.arxiv_id:
            conditions.append(Paper.arxiv_id == ref.arxiv_id)
        if ref.doi:
            conditions.append(Paper.doi == ref.doi)
        if ref.semantic_scholar_id:
            conditions.append(Paper.semantic_scholar_id == ref.semantic_scholar_id)
        if not conditions:
            return None
        result = await self.db.scalars(select(Paper).where(or_(*conditions)).limit(1))
        return result.first()

    async def create_pending(self, ref: PaperReference) -> Paper:
        paper = Paper(
            arxiv_id=ref.arxiv_id,
            doi=ref.doi,
            semantic_scholar_id=ref.semantic_scholar_id,
            title=f"Pending ingestion: {ref.display_id()}",
            authors=[],
            source="arxiv"
            if ref.arxiv_id
            else "semantic_scholar"
            if ref.semantic_scholar_id
            else "manual",
        )
        self.db.add(paper)
        await self.db.flush()
        return paper

    @staticmethod
    def apply_metadata(paper: Paper, data: DiscoveredPaper) -> None:
        paper.title = data.title
        paper.abstract = data.abstract
        paper.authors = list(data.authors)
        paper.publication_date = data.publication_date
        paper.source_url = data.source_url
        paper.pdf_url = data.pdf_url
        paper.source = data.source
        # Keep identifiers we already have; fill the ones the pipeline discovered.
        paper.arxiv_id = paper.arxiv_id or data.arxiv_id
        paper.doi = paper.doi or data.doi
        paper.semantic_scholar_id = paper.semantic_scholar_id or data.semantic_scholar_id
        extra = dict(data.metadata)
        if data.citation_count is not None:
            extra["citation_count"] = data.citation_count
        paper.paper_metadata = extra

    async def replace_chunks(self, paper: Paper, chunks: list[ChunkData]) -> list[PaperChunk]:
        await self.db.execute(delete(PaperChunk).where(PaperChunk.paper_id == paper.id))
        rows = [
            PaperChunk(
                paper_id=paper.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                chunk_metadata=dict(chunk.metadata),
            )
            for chunk in chunks
        ]
        self.db.add_all(rows)
        await self.db.flush()
        return rows
