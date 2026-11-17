"""Paper search / ingestion orchestration (backend side of the Data Pipeline + RAG modules)."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import AppError, BadRequestError, ConflictError
from app.db.session import SessionFactory
from app.integrations.base import call_integration, ensure_available
from app.integrations.paper_pipeline.base import PaperReference, PaperSearchQuery
from app.integrations.registry import Integrations
from app.integrations.retrieval.base import ChunkToIndex, IndexRequest
from app.models import JobType, ProcessingStatus, User
from app.repositories.papers import PaperRepository
from app.repositories.research import ResearchRepository
from app.schemas.paper import (
    IngestItem,
    PaperIngestRequest,
    PaperIngestResponse,
    PaperSearchResponse,
    PaperSearchResult,
)
from app.schemas.research import JobOut

logger = logging.getLogger(__name__)


async def search_papers(
    db: AsyncSession, settings: Settings, integrations: Integrations, query: PaperSearchQuery
) -> PaperSearchResponse:
    if query.year_from and query.year_to and query.year_from > query.year_to:
        raise BadRequestError("year_from must be <= year_to")
    pipeline = integrations.paper_pipeline
    ensure_available(pipeline)
    found = await call_integration(
        pipeline, pipeline.search(query), timeout=settings.integration_timeout_seconds
    )

    repo = PaperRepository(db)
    items: list[PaperSearchResult] = []
    for paper in found[: query.limit]:
        existing = await repo.find_by_reference(paper)
        items.append(
            PaperSearchResult(
                **paper.model_dump(),
                paper_id=existing.id if existing else None,
                processing_status=existing.processing_status if existing else None,  # type: ignore[arg-type]
            )
        )
    return PaperSearchResponse(
        query=query.query, items=items, total=len(items), provider=pipeline.info()
    )


async def create_ingest_job(
    db: AsyncSession, integrations: Integrations, user: User, request: PaperIngestRequest
) -> tuple[PaperIngestResponse, bool]:
    """Create Paper rows + a job. Returns (response, has_work_to_run)."""
    pipeline = integrations.paper_pipeline
    ensure_available(pipeline)

    repo = PaperRepository(db)
    items: list[IngestItem] = []
    queued: list[uuid.UUID] = []
    try:
        for ref in request.papers:
            paper = await repo.find_by_reference(ref)
            reason: str | None = None
            if paper is None:
                paper = await repo.create_pending(ref)
            elif paper.id in queued:
                reason = "duplicate_in_request"
            elif not request.force and paper.processing_status == ProcessingStatus.READY:
                reason = "already_ingested"
            elif not request.force and paper.processing_status in (
                ProcessingStatus.PENDING,
                ProcessingStatus.PROCESSING,
            ):
                reason = "in_progress"

            if reason is None:
                paper.processing_status = ProcessingStatus.PENDING
                paper.processing_error = None
                queued.append(paper.id)
            items.append(
                IngestItem(
                    reference=ref,
                    paper_id=paper.id,
                    action="skipped" if reason else "queued",
                    reason=reason,
                )
            )

        jobs = ResearchRepository(db)
        job = await jobs.create_job(
            user_id=user.id,
            job_type=JobType.PAPER_INGEST,
            input={"paper_ids": [str(pid) for pid in queued], "force": request.force},
        )
        if not queued:
            jobs.mark_finished(job, result={"papers": [], "succeeded": 0, "failed": 0})
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError(
            "A paper with one of these identifiers is being created concurrently; retry",
            code="PAPER_CONFLICT",
        ) from exc

    await db.refresh(job)
    response = PaperIngestResponse(
        job=JobOut.model_validate(job), items=items, provider=pipeline.info()
    )
    return response, bool(queued)


async def _process_paper(
    session_factory: SessionFactory,
    settings: Settings,
    integrations: Integrations,
    paper_id: uuid.UUID,
) -> dict[str, Any]:
    pipeline, retrieval = integrations.paper_pipeline, integrations.retrieval
    async with session_factory() as db:
        repo = PaperRepository(db)
        paper = await repo.get(paper_id)
        if paper is None:
            return {"paper_id": str(paper_id), "status": "failed", "error": "Paper was deleted"}
        paper.processing_status = ProcessingStatus.PROCESSING
        await db.commit()

        stage = "fetch"
        try:
            ref = PaperReference(
                arxiv_id=paper.arxiv_id,
                doi=paper.doi,
                semantic_scholar_id=paper.semantic_scholar_id,
            )
            processed = await call_integration(
                pipeline, pipeline.fetch_and_process(ref), timeout=settings.ingest_timeout_seconds
            )
            stage = "store"
            repo.apply_metadata(paper, processed.paper)
            chunks = await repo.replace_chunks(paper, processed.chunks)
            await db.commit()

            stage = "index"
            index_request = IndexRequest(
                paper_id=paper.id,
                chunks=[
                    ChunkToIndex(
                        chunk_id=c.id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        metadata=c.chunk_metadata,
                    )
                    for c in chunks
                ],
            )
            index_result = await call_integration(
                retrieval,
                retrieval.index_chunks(index_request),
                timeout=settings.ingest_timeout_seconds,
            )
            paper.processing_status = ProcessingStatus.READY
            paper.processing_error = None
            await db.commit()
            return {
                "paper_id": str(paper.id),
                "status": "ready",
                "chunks": len(chunks),
                "indexed": index_result.indexed_count,
            }
        except (AppError, IntegrityError) as exc:
            await db.rollback()
            message = (
                exc.message
                if isinstance(exc, AppError)
                else "Identifier conflict with an existing paper"
            )
            error = f"{stage} failed: {message}"
            logger.warning("Ingestion of paper %s failed: %s", paper_id, error)
            failed = await repo.get(paper_id)
            if failed is not None:
                failed.processing_status = ProcessingStatus.FAILED
                failed.processing_error = error
                await db.commit()
            return {"paper_id": str(paper_id), "status": "failed", "error": error}


async def run_ingest_job(
    session_factory: SessionFactory,
    settings: Settings,
    integrations: Integrations,
    job_id: uuid.UUID,
) -> None:
    """Background task: process every queued paper of an ingest job."""
    async with session_factory() as db:
        jobs = ResearchRepository(db)
        job = await jobs.get_job(job_id)
        if job is None:
            return
        try:
            jobs.mark_running(job)
            await db.commit()

            results = []
            for raw_id in job.input.get("paper_ids", []):
                results.append(
                    await _process_paper(session_factory, settings, integrations, uuid.UUID(raw_id))
                )
            failed = sum(1 for r in results if r["status"] == "failed")
            error = "All papers failed to ingest" if results and failed == len(results) else None
            jobs.mark_finished(
                job,
                result={"papers": results, "succeeded": len(results) - failed, "failed": failed},
                error=error,
            )
            await db.commit()
        except Exception:
            logger.exception("Ingest job %s crashed", job_id)
            await db.rollback()
            job = await jobs.get_job(job_id)
            if job is not None:
                jobs.mark_finished(job, error="INTERNAL_ERROR: ingest job crashed")
                await db.commit()
