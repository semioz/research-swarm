from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import auth, experiments, jobs, papers, research, retrieval
from app.schemas.common import COMMON_ERROR_RESPONSES

api_v1_router = APIRouter(responses=COMMON_ERROR_RESPONSES)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(papers.router)
api_v1_router.include_router(retrieval.router)
api_v1_router.include_router(research.router)
api_v1_router.include_router(jobs.router)
api_v1_router.include_router(experiments.router)
