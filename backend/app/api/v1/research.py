from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Response, status
from fastapi.responses import JSONResponse

from app.api.deps import (
    CurrentUser,
    DbSession,
    IntegrationsDep,
    PaginationDep,
    SessionFactoryDep,
    SettingsDep,
)
from app.core.errors import NotFoundError
from app.repositories.research import ResearchRepository
from app.schemas.common import ErrorResponse, Page
from app.schemas.research import (
    JobOut,
    MessageOut,
    ResearchQueryRequest,
    ResearchQueryResponse,
    SessionCreate,
    SessionDetail,
    SessionOut,
)
from app.services import research as research_service

router = APIRouter(prefix="/research", tags=["research"])


@router.post("/sessions", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
async def create_session(data: SessionCreate, db: DbSession, user: CurrentUser) -> SessionOut:
    title = (data.title or "").strip() or "Untitled research"
    session = await ResearchRepository(db).create_session(user.id, title)
    await db.commit()
    await db.refresh(session)
    return SessionOut.model_validate(session)


@router.get("/sessions", response_model=Page[SessionOut], summary="List my sessions (newest first)")
async def list_sessions(
    db: DbSession, user: CurrentUser, pagination: PaginationDep
) -> Page[SessionOut]:
    rows, total = await ResearchRepository(db).list_sessions(
        user.id, offset=pagination.offset, limit=pagination.page_size
    )
    return Page(
        items=[SessionOut.model_validate(r) for r in rows],
        total=total,
        page=pagination.page,
        page_size=pagination.page_size,
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetail,
    responses={404: {"model": ErrorResponse}},
)
async def get_session(session_id: uuid.UUID, db: DbSession, user: CurrentUser) -> SessionDetail:
    session = await ResearchRepository(db).get_session(session_id, user.id, with_messages=True)
    if session is None:
        raise NotFoundError("Research session not found")
    return SessionDetail.model_validate(session)


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
)
async def delete_session(session_id: uuid.UUID, db: DbSession, user: CurrentUser) -> Response:
    repo = ResearchRepository(db)
    session = await repo.get_session(session_id, user.id)
    if session is None:
        raise NotFoundError("Research session not found")
    await repo.delete_session(session)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/query",
    response_model=ResearchQueryResponse,
    summary="Ask the research agent (sync, or background with polling)",
    responses={
        202: {"model": ResearchQueryResponse, "description": "background=true: job accepted"},
        404: {"model": ErrorResponse, "description": "session_id not found"},
        502: {"model": ErrorResponse, "description": "INTEGRATION_ERROR (agent failed)"},
        503: {"model": ErrorResponse, "description": "INTEGRATION_UNAVAILABLE"},
        504: {"model": ErrorResponse, "description": "INTEGRATION_TIMEOUT"},
    },
)
async def research_query(
    data: ResearchQueryRequest,
    background: BackgroundTasks,
    db: DbSession,
    user: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
    session_factory: SessionFactoryDep,
) -> ResearchQueryResponse | JSONResponse:
    session, user_message, job = await research_service.submit_query(db, integrations, user, data)
    provider = integrations.agent.info()

    if data.background:
        background.add_task(
            research_service.run_research_job, session_factory, settings, integrations, job.id
        )
        body = ResearchQueryResponse(
            session_id=session.id,
            job=JobOut.model_validate(job),
            user_message=MessageOut.model_validate(user_message),
            assistant_message=None,
            provider=provider,
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED, content=body.model_dump(mode="json")
        )

    error = await research_service.execute_research_job(
        session_factory, settings, integrations, job.id
    )
    if error is not None:
        error.details = {
            **(error.details if isinstance(error.details, dict) else {}),
            "job_id": str(job.id),
            "session_id": str(session.id),
        }
        raise error

    repo = ResearchRepository(db)
    await db.refresh(job)
    assistant = await repo.get_message(uuid.UUID(job.result["assistant_message_id"]))  # type: ignore[index]
    return ResearchQueryResponse(
        session_id=session.id,
        job=JobOut.model_validate(job),
        user_message=MessageOut.model_validate(user_message),
        assistant_message=MessageOut.model_validate(assistant),
        provider=provider,
    )
