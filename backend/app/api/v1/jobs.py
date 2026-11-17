from __future__ import annotations

import uuid

from fastapi import APIRouter

from app.api.deps import CurrentUser, DbSession, PaginationDep
from app.core.errors import NotFoundError
from app.repositories.research import ResearchRepository
from app.schemas.common import ErrorResponse, Page
from app.schemas.research import JobOut

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("", response_model=Page[JobOut], summary="List my jobs (newest first)")
async def list_jobs(db: DbSession, user: CurrentUser, pagination: PaginationDep) -> Page[JobOut]:
    rows, total = await ResearchRepository(db).list_jobs(
        user.id, offset=pagination.offset, limit=pagination.page_size
    )
    return Page(
        items=[JobOut.model_validate(r) for r in rows],
        total=total,
        page=pagination.page,
        page_size=pagination.page_size,
    )


@router.get(
    "/{job_id}",
    response_model=JobOut,
    summary="Poll a background job",
    responses={404: {"model": ErrorResponse}},
)
async def get_job(job_id: uuid.UUID, db: DbSession, user: CurrentUser) -> JobOut:
    job = await ResearchRepository(db).get_job(job_id, user.id)
    if job is None:
        raise NotFoundError("Job not found")
    return JobOut.model_validate(job)
