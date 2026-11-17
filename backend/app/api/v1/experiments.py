from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Path, Query, Response, status

from app.api.deps import CurrentUser, DbSession, IntegrationsDep, SettingsDep
from app.core.errors import ConflictError, NotFoundError
from app.integrations.base import call_integration, ensure_available
from app.integrations.experiments.base import RunListQuery
from app.repositories.experiments import ExperimentConnectionRepository
from app.schemas.common import ErrorResponse
from app.schemas.experiment import (
    ConnectionCreate,
    ConnectionOut,
    ExperimentCompareRequest,
    ExperimentCompareResponse,
    ProjectListResponse,
    RunDetailResponse,
    RunListResponse,
)

router = APIRouter(prefix="/experiments", tags=["experiments"])

_ERRORS = {
    404: {"model": ErrorResponse},
    502: {"model": ErrorResponse, "description": "INTEGRATION_ERROR"},
    503: {"model": ErrorResponse, "description": "INTEGRATION_UNAVAILABLE"},
    504: {"model": ErrorResponse, "description": "INTEGRATION_TIMEOUT"},
}
_PROJECT_PATTERN = r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$"
ProjectQuery = Annotated[
    str, Query(pattern=_PROJECT_PATTERN, max_length=257, description="W&B 'entity/project'")
]


@router.get("/projects", response_model=ProjectListResponse, responses=_ERRORS)
async def list_projects(
    _: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
    entity: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_.\-]+$", max_length=128)] = None,
) -> ProjectListResponse:
    service = integrations.experiments
    ensure_available(service)
    items = await call_integration(
        service,
        service.list_projects(entity or settings.wandb_entity),
        timeout=settings.integration_timeout_seconds,
    )
    return ProjectListResponse(items=items, provider=service.info())


@router.get("/runs", response_model=RunListResponse, responses=_ERRORS)
async def list_runs(
    _: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
    project: ProjectQuery,
    state: Annotated[str | None, Query(max_length=32)] = None,
    tags: Annotated[list[str] | None, Query(max_length=20)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> RunListResponse:
    service = integrations.experiments
    ensure_available(service)
    query = RunListQuery(project=project, state=state, tags=tags or [], limit=limit)
    items = await call_integration(
        service, service.list_runs(query), timeout=settings.integration_timeout_seconds
    )
    return RunListResponse(project=project, items=items, provider=service.info())


@router.get("/runs/{run_id}", response_model=RunDetailResponse, responses=_ERRORS)
async def get_run(
    _: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
    run_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9_.\-]+$", max_length=128)],
    project: ProjectQuery,
    include_history: bool = True,
    metric_keys: Annotated[list[str] | None, Query(max_length=50)] = None,
) -> RunDetailResponse:
    service = integrations.experiments
    ensure_available(service)
    run = await call_integration(
        service,
        service.get_run(project, run_id, include_history=include_history, metric_keys=metric_keys),
        timeout=settings.integration_timeout_seconds,
    )
    return RunDetailResponse(run=run, provider=service.info())


@router.post("/compare", response_model=ExperimentCompareResponse, responses=_ERRORS)
async def compare_runs(
    data: ExperimentCompareRequest,
    _: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
) -> ExperimentCompareResponse:
    service = integrations.experiments
    ensure_available(service)
    comparison = await call_integration(
        service, service.compare_runs(data), timeout=settings.integration_timeout_seconds
    )
    return ExperimentCompareResponse(comparison=comparison, provider=service.info())


# --- Connections: which W&B projects a user follows (pointer only, no secrets) ---------------


@router.get("/connections", response_model=list[ConnectionOut])
async def list_connections(db: DbSession, user: CurrentUser) -> list[ConnectionOut]:
    rows = await ExperimentConnectionRepository(db).list(user.id)
    return [ConnectionOut.model_validate(r) for r in rows]


@router.post(
    "/connections",
    response_model=ConnectionOut,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse}},
)
async def create_connection(
    data: ConnectionCreate, db: DbSession, user: CurrentUser
) -> ConnectionOut:
    repo = ExperimentConnectionRepository(db)
    if await repo.find(user.id, data.provider, data.entity, data.project):
        raise ConflictError("Project is already connected", code="CONNECTION_EXISTS")
    connection = await repo.create(
        user_id=user.id,
        provider=data.provider,
        entity=data.entity,
        project=data.project,
        display_name=data.display_name,
    )
    await db.commit()
    await db.refresh(connection)
    return ConnectionOut.model_validate(connection)


@router.delete(
    "/connections/{connection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
)
async def delete_connection(connection_id: uuid.UUID, db: DbSession, user: CurrentUser) -> Response:
    repo = ExperimentConnectionRepository(db)
    connection = await repo.get(connection_id, user.id)
    if connection is None:
        raise NotFoundError("Connection not found")
    await repo.delete(connection)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
