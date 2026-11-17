"""Liveness (/health) and readiness (/ready) probes."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app import __version__
from app.api.deps import IntegrationsDep, SettingsDep
from app.schemas.health import CheckResult, HealthResponse, ReadinessResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


@lru_cache(maxsize=1)
def _alembic_head() -> str | None:
    """Head revision shipped with this code (computed once per process)."""
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        config = Config(str(ALEMBIC_INI))
        config.set_main_option("script_location", str(ALEMBIC_INI.parent / "alembic"))
        return ScriptDirectory.from_config(config).get_current_head()
    except Exception:  # pragma: no cover - only if alembic files are missing
        logger.exception("Could not determine Alembic head revision")
        return None


@router.get("/health", response_model=HealthResponse, summary="Liveness probe (no I/O)")
async def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=__version__,
        environment=settings.app_env,
        timestamp=datetime.now(UTC),
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe: database, pgvector, migrations",
    responses={503: {"model": ReadinessResponse, "description": "Not ready"}},
)
async def ready(
    request: Request, integrations: IntegrationsDep, settings: SettingsDep
) -> JSONResponse:
    checks: dict[str, CheckResult] = {}
    engine = request.app.state.engine
    dialect = engine.dialect.name

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            checks["database"] = CheckResult(status="ok", detail=dialect)

            if dialect == "postgresql":
                version = (
                    await conn.execute(
                        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                    )
                ).scalar_one_or_none()
                checks["pgvector"] = (
                    CheckResult(status="ok", detail=f"vector {version}")
                    if version
                    else CheckResult(status="error", detail="extension 'vector' not installed")
                )
                head = _alembic_head()
                try:
                    current = (
                        await conn.execute(text("SELECT version_num FROM alembic_version"))
                    ).scalar_one_or_none()
                except Exception:
                    current = None
                if current and current == head:
                    checks["migrations"] = CheckResult(status="ok", detail=current)
                else:
                    checks["migrations"] = CheckResult(
                        status="error", detail=f"database at {current or 'none'}, code at {head}"
                    )
            else:
                checks["pgvector"] = CheckResult(status="skipped", detail=f"dialect={dialect}")
                checks["migrations"] = CheckResult(status="skipped", detail=f"dialect={dialect}")
    except Exception as exc:
        logger.warning("Readiness DB check failed: %s", type(exc).__name__)
        checks["database"] = CheckResult(status="error", detail=type(exc).__name__)

    is_ready = all(check.status != "error" for check in checks.values())
    body = ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        checks=checks,
        integrations=integrations.describe(),
        timestamp=datetime.now(UTC),
    )
    return JSONResponse(status_code=200 if is_ready else 503, content=body.model_dump(mode="json"))
