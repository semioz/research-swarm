"""FastAPI application factory.

Run locally:  uvicorn app.main:app --reload       (from the backend/ directory)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.health import router as health_router
from app.api.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.db.session import create_engine, create_session_factory
from app.integrations.registry import build_integrations

logger = logging.getLogger(__name__)

DESCRIPTION = """
Backend API for **AI Research Copilot** - an agentic RAG system for scientific research
and experiment analysis.

* Authenticate with `POST /api/v1/auth/login`, then click **Authorize** and paste the token.
* Responses that come from a mock integration carry `provider.is_mock = true`. Mock data is
  placeholder content, never a real research result.
* Full contract: `docs/API_CONTRACT.md` in the repository.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    integrations = build_integrations(settings, session_factory)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s v%s (env=%s, db=%s)",
            settings.app_name,
            __version__,
            settings.app_env,
            engine.dialect.name,
        )
        for info in integrations.describe():
            logger.info(
                "Integration %-15s -> %s%s",
                info.integration,
                info.name,
                " (MOCK)" if info.is_mock else "",
            )
        yield
        await integrations.aclose()
        await engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.integrations = integrations

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    # Added last -> outermost: every response (including CORS/errors) gets a request id.
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
