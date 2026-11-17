"""MOCK retrieval: naive keyword-overlap ranking over stored chunks.

Returns real chunk rows from the database, but the ranking is NOT semantic search and no
embeddings are produced. Responses are flagged with ``is_mock=true``.
"""

from __future__ import annotations

import re
from typing import ClassVar

from sqlalchemy import select

from app.integrations.retrieval.base import (
    IndexRequest,
    IndexResult,
    RetrievalQuery,
    RetrievalService,
    RetrievedChunk,
)
from app.models import Paper, PaperChunk
from app.schemas.common import Citation

_TOKEN = re.compile(r"[a-z0-9]+")
_MAX_SCANNED_CHUNKS = 5000


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if len(t) > 2}


class MockRetrievalService(RetrievalService):
    provider_name: ClassVar[str] = "mock"
    is_mock: ClassVar[bool] = True

    async def index_chunks(self, request: IndexRequest) -> IndexResult:
        # No embeddings are produced by the mock.
        return IndexResult(paper_id=request.paper_id, indexed_count=0, embedding_model=None)

    async def retrieve(self, query: RetrievalQuery) -> list[RetrievedChunk]:
        query_tokens = _tokens(query.query)
        if not query_tokens:
            return []

        stmt = (
            select(PaperChunk, Paper)
            .join(Paper, Paper.id == PaperChunk.paper_id)
            .order_by(PaperChunk.created_at.desc())
            .limit(_MAX_SCANNED_CHUNKS)
        )
        if query.paper_ids:
            stmt = stmt.where(PaperChunk.paper_id.in_(query.paper_ids))

        async with self.context.session_factory() as session:
            rows = (await session.execute(stmt)).all()

        scored: list[tuple[float, PaperChunk, Paper]] = []
        for chunk, paper in rows:
            overlap = len(query_tokens & _tokens(chunk.content))
            if overlap:
                scored.append((overlap / len(query_tokens), chunk, paper))
        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[RetrievedChunk] = []
        for ref, (score, chunk, paper) in enumerate(scored[: query.top_k], start=1):
            if query.min_score is not None and score < query.min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    paper_id=paper.id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=round(score, 4),
                    metadata=chunk.chunk_metadata or {},
                    citation=Citation(
                        ref=ref,
                        title=paper.title,
                        paper_id=paper.id,
                        chunk_id=chunk.id,
                        arxiv_id=paper.arxiv_id,
                        doi=paper.doi,
                        authors=list(paper.authors or []),
                        year=paper.publication_date.year if paper.publication_date else None,
                        url=paper.source_url,
                        snippet=chunk.content[:280],
                        score=round(score, 4),
                    ),
                )
            )
        return results
