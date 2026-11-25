"""(Re)build chunk embeddings for papers that are already ingested.

Needed after migration 0002 (old vectors cleared), after changing RAG_EMBEDDING_MODEL, or when
ingestion ran with the mock retrieval provider.

    python -m app.modules.rag.reindex              # chunks without a current-model vector
    python -m app.modules.rag.reindex --all        # every chunk of every ready paper
    python -m app.modules.rag.reindex --paper-id <uuid> --dry-run
"""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from sqlalchemy import or_, select

from app.db.session import SessionFactory
from app.integrations.base import IntegrationError
from app.integrations.retrieval.base import ChunkToIndex, IndexRequest, RetrievalService
from app.models import Paper, PaperChunk, ProcessingStatus

logger = logging.getLogger(__name__)


@dataclass
class ReindexReport:
    papers: int = 0
    chunks: int = 0
    indexed: int = 0
    failed_papers: list[str] = field(default_factory=list)
    seconds: float = 0.0


async def chunks_to_index(
    session_factory: SessionFactory,
    model: str,
    *,
    all_chunks: bool = False,
    paper_ids: list[uuid.UUID] | None = None,
) -> dict[uuid.UUID, list[ChunkToIndex]]:
    stmt = (
        select(PaperChunk.id, PaperChunk.paper_id, PaperChunk.chunk_index, PaperChunk.content)
        .join(Paper, Paper.id == PaperChunk.paper_id)
        .where(Paper.processing_status == ProcessingStatus.READY.value)
        .order_by(PaperChunk.paper_id, PaperChunk.chunk_index)
    )
    if not all_chunks:
        stmt = stmt.where(or_(PaperChunk.embedding.is_(None), PaperChunk.embedding_model != model))
    if paper_ids:
        stmt = stmt.where(PaperChunk.paper_id.in_(paper_ids))
    async with session_factory() as db:
        rows = (await db.execute(stmt)).all()
    grouped: dict[uuid.UUID, list[ChunkToIndex]] = defaultdict(list)
    for chunk_id, paper_id, index, content in rows:
        grouped[paper_id].append(
            ChunkToIndex(chunk_id=chunk_id, chunk_index=index, content=content)
        )
    return dict(grouped)


async def reindex(
    service: RetrievalService,
    session_factory: SessionFactory,
    model: str,
    *,
    all_chunks: bool = False,
    paper_ids: list[uuid.UUID] | None = None,
    dry_run: bool = False,
) -> ReindexReport:
    started = time.perf_counter()
    work = await chunks_to_index(session_factory, model, all_chunks=all_chunks, paper_ids=paper_ids)
    report = ReindexReport(papers=len(work), chunks=sum(len(c) for c in work.values()))
    if dry_run:
        return report
    for number, (paper_id, chunks) in enumerate(work.items(), start=1):
        try:
            result = await service.index_chunks(IndexRequest(paper_id=paper_id, chunks=chunks))
        except IntegrationError as exc:
            logger.warning("Paper %s failed: %s", paper_id, exc.message)
            report.failed_papers.append(str(paper_id))
            continue
        report.indexed += result.indexed_count
        logger.info(
            "[%d/%d] paper %s: %d chunk(s)", number, len(work), paper_id, result.indexed_count
        )
    report.seconds = round(time.perf_counter() - started, 1)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--all", action="store_true", help="re-embed every chunk")
    parser.add_argument("--paper-id", action="append", type=uuid.UUID, default=[])
    parser.add_argument("--dry-run", action="store_true", help="only count the work")
    args = parser.parse_args(argv)

    from app.modules.rag.cli import run_with_service

    async def run(service, session_factory) -> ReindexReport:
        return await reindex(
            service,
            session_factory,
            service.embedder.model_name,
            all_chunks=args.all,
            paper_ids=args.paper_id or None,
            dry_run=args.dry_run,
        )

    report = run_with_service(run)
    print(
        f"papers={report.papers} chunks={report.chunks} indexed={report.indexed} "
        f"failed={len(report.failed_papers)} seconds={report.seconds}"
        + (" (dry run)" if args.dry_run else "")
    )
    return 1 if report.failed_papers else 0


if __name__ == "__main__":
    raise SystemExit(main())
