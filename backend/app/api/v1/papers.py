from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Query, status

from app.api.deps import (
    CurrentUser,
    DbSession,
    IntegrationsDep,
    PaginationDep,
    SessionFactoryDep,
    SettingsDep,
)
from app.core.errors import NotFoundError
from app.repositories.papers import PaperRepository
from app.schemas.common import ErrorResponse, Page
from app.schemas.paper import (
    ChunkOut,
    PaperDetail,
    PaperIngestRequest,
    PaperIngestResponse,
    PaperOut,
    PaperSearchRequest,
    PaperSearchResponse,
    ProcessingStatusLiteral,
)
from app.services import papers as paper_service

router = APIRouter(prefix="/papers", tags=["papers"])

_INTEGRATION_ERRORS = {
    502: {"model": ErrorResponse, "description": "INTEGRATION_ERROR"},
    503: {"model": ErrorResponse, "description": "INTEGRATION_UNAVAILABLE"},
    504: {"model": ErrorResponse, "description": "INTEGRATION_TIMEOUT"},
}


@router.get("", response_model=Page[PaperOut], summary="List papers in the shared library")
async def list_papers(
    db: DbSession,
    _: CurrentUser,
    pagination: PaginationDep,
    q: Annotated[str | None, Query(max_length=200, description="Title/abstract contains")] = None,
    status_filter: Annotated[ProcessingStatusLiteral | None, Query(alias="status")] = None,
) -> Page[PaperOut]:
    rows, total = await PaperRepository(db).list(
        q=q.strip() if q else None,
        status=status_filter,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    return Page(
        items=[PaperOut.model_validate(r) for r in rows],
        total=total,
        page=pagination.page,
        page_size=pagination.page_size,
    )


@router.get(
    "/{paper_id}",
    response_model=PaperDetail,
    responses={404: {"model": ErrorResponse}},
)
async def get_paper(paper_id: uuid.UUID, db: DbSession, _: CurrentUser) -> PaperDetail:
    repo = PaperRepository(db)
    paper = await repo.get(paper_id)
    if paper is None:
        raise NotFoundError("Paper not found")
    chunk_count, embedded = await repo.chunk_counts(paper_id)
    return PaperDetail(
        **PaperOut.model_validate(paper).model_dump(),
        chunk_count=chunk_count,
        embedded_chunk_count=embedded,
    )


@router.get(
    "/{paper_id}/chunks",
    response_model=Page[ChunkOut],
    responses={404: {"model": ErrorResponse}},
)
async def list_paper_chunks(
    paper_id: uuid.UUID, db: DbSession, _: CurrentUser, pagination: PaginationDep
) -> Page[ChunkOut]:
    repo = PaperRepository(db)
    if await repo.get(paper_id) is None:
        raise NotFoundError("Paper not found")
    rows, total = await repo.list_chunks(
        paper_id, offset=pagination.offset, limit=pagination.page_size
    )
    items = [
        ChunkOut.model_validate(row).model_copy(update={"has_embedding": row.embedding is not None})
        for row in rows
    ]
    return Page(items=items, total=total, page=pagination.page, page_size=pagination.page_size)


@router.post(
    "/search",
    response_model=PaperSearchResponse,
    summary="Discover papers on arXiv / Semantic Scholar (nothing is stored)",
    responses={400: {"model": ErrorResponse}, **_INTEGRATION_ERRORS},
)
async def search_papers(
    data: PaperSearchRequest,
    db: DbSession,
    _: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
) -> PaperSearchResponse:
    return await paper_service.search_papers(db, settings, integrations, data)


@router.post(
    "/ingest",
    response_model=PaperIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue papers for download, parsing, chunking and indexing",
    responses={409: {"model": ErrorResponse}, **_INTEGRATION_ERRORS},
)
async def ingest_papers(
    data: PaperIngestRequest,
    background: BackgroundTasks,
    db: DbSession,
    user: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
    session_factory: SessionFactoryDep,
) -> PaperIngestResponse:
    response, has_work = await paper_service.create_ingest_job(db, integrations, user, data)
    if has_work:
        background.add_task(
            paper_service.run_ingest_job, session_factory, settings, integrations, response.job.id
        )
    return response
