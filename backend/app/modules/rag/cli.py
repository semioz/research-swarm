"""Shared bootstrapping for the RAG command-line tools."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from typing import TypeVar

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import SessionFactory, create_engine, create_session_factory
from app.integrations.base import ProviderContext
from app.modules.rag.service import PgVectorRetrievalService
from app.modules.rag.settings import RagSettings

T = TypeVar("T")


def run_with_service(
    main: Callable[[PgVectorRetrievalService, SessionFactory], Awaitable[T]],
    *,
    rag_settings: RagSettings | None = None,
) -> T:
    """Build the real provider from env/.env and run ``main`` on a fresh event loop."""
    settings = get_settings()
    configure_logging(settings.log_level)

    async def runner() -> T:
        engine = create_engine(settings)
        session_factory = create_session_factory(engine)
        service = PgVectorRetrievalService(
            ProviderContext(settings=settings, session_factory=session_factory),
            settings=rag_settings or RagSettings(preload=False),
        )
        try:
            return await main(service, session_factory)
        finally:
            await service.aclose()
            await engine.dispose()

    if sys.platform == "win32":  # psycopg's async driver needs the selector loop on Windows
        return asyncio.run(runner(), loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(runner())
