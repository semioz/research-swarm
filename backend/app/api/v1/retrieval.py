from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import CurrentUser, IntegrationsDep, SettingsDep
from app.integrations.base import call_integration, ensure_available
from app.schemas.common import ErrorResponse
from app.schemas.paper import RetrievalSearchRequest, RetrievalSearchResponse

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    summary="Semantic search over ingested paper chunks (RAG module)",
    responses={
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def retrieval_search(
    data: RetrievalSearchRequest,
    _: CurrentUser,
    settings: SettingsDep,
    integrations: IntegrationsDep,
) -> RetrievalSearchResponse:
    retrieval = integrations.retrieval
    ensure_available(retrieval)
    items = await call_integration(
        retrieval, retrieval.retrieve(data), timeout=settings.integration_timeout_seconds
    )
    return RetrievalSearchResponse(query=data.query, items=items, provider=retrieval.info())
