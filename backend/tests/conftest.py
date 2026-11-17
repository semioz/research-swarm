"""Test fixtures.

By default tests run against a throw-away SQLite file (no Docker, no credentials).
Set TEST_DATABASE_URL to run the same suite against PostgreSQL + pgvector, e.g.

    TEST_DATABASE_URL=postgresql+psycopg://research:research@localhost:5432/research_copilot_test
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import Settings
from app.main import create_app
from app.models import Base

if sys.platform == "win32":
    # psycopg's async mode needs a selector loop on Windows (only matters for PostgreSQL).
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

BACKEND_DIR = Path(__file__).resolve().parents[1]
_migrated_urls: set[str] = set()


def _alembic_upgrade(url: str) -> None:
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.cmd_opts = argparse.Namespace(x=[f"db_url={url}"])
    command.upgrade(config, "head")


async def prepare_database(engine: AsyncEngine) -> None:
    """SQLite: fresh schema via create_all. PostgreSQL: real Alembic migrations once per run
    (on a wiped schema), then TRUNCATE between tests."""
    if engine.dialect.name != "postgresql":
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
        return

    url = engine.url.render_as_string(hide_password=False)
    if url not in _migrated_urls:
        async with engine.begin() as conn:
            await conn.execute(text("DROP SCHEMA public CASCADE"))
            await conn.execute(text("CREATE SCHEMA public"))
        # env.py calls asyncio.run(), so run Alembic in a worker thread.
        await asyncio.to_thread(_alembic_upgrade, url)
        _migrated_urls.add(url)
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    async with engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))


def make_settings(database_url: str, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": database_url,
        "app_env": "test",
        "jwt_secret_key": "test-secret-key-that-is-long-enough-for-hs256",
        "log_level": "WARNING",
        "paper_pipeline_provider": "mock",
        "retrieval_provider": "mock",
        "agent_provider": "mock",
        "experiment_provider": "mock",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture
def database_url(tmp_path) -> str:
    return os.environ.get("TEST_DATABASE_URL") or f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"


@pytest.fixture
def settings_overrides() -> dict[str, Any]:
    """Override in a test module to change provider settings for that module."""
    return {}


@pytest.fixture
async def app(database_url: str, settings_overrides: dict[str, Any]) -> AsyncIterator[FastAPI]:
    application = create_app(make_settings(database_url, **settings_overrides))
    await prepare_database(application.state.engine)
    yield application
    await application.state.engine.dispose()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.fixture
def register_user(client: httpx.AsyncClient) -> Callable[..., Any]:
    async def _register(
        email: str = "alice@example.com", password: str = "correct-horse-1"
    ) -> dict:
        response = await client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password, "full_name": "Test"},
        )
        assert response.status_code == 201, response.text
        body = response.json()
        return {
            "user": body["user"],
            "token": body["access_token"],
            "headers": {"Authorization": f"Bearer {body['access_token']}"},
        }

    return _register


@pytest.fixture
async def auth_headers(register_user: Callable[..., Any]) -> dict[str, str]:
    return (await register_user())["headers"]


def assert_error(response: httpx.Response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    assert "request_id" in body["error"]
    return body["error"]
