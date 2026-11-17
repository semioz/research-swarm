from __future__ import annotations

from tests.conftest import make_settings


async def test_health_is_ok(client):
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert body["version"]
    assert response.headers["x-request-id"]


async def test_request_id_is_propagated(client):
    response = await client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["x-request-id"] == "abc123"


async def test_ready_reports_database_and_integrations(client, app):
    response = await client.get("/ready")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["database"]["status"] == "ok"
    integrations = {i["integration"]: i for i in body["integrations"]}
    assert set(integrations) == {"paper_pipeline", "retrieval", "agent", "experiments"}
    assert all(i["is_mock"] for i in integrations.values())
    if app.state.engine.dialect.name == "postgresql":
        assert body["checks"]["pgvector"]["status"] == "ok"
        assert body["checks"]["migrations"]["status"] == "ok"


async def test_ready_returns_503_when_database_is_down(tmp_path):
    import httpx

    from app.main import create_app

    missing_dir = tmp_path / "does-not-exist" / "db.sqlite"
    application = create_app(make_settings(f"sqlite+aiosqlite:///{missing_dir}"))
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        response = await c.get("/ready")
    await application.state.engine.dispose()
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"]["status"] == "error"


async def test_unknown_route_uses_error_format(client):
    response = await client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_openapi_and_docs_available(client):
    spec = (await client.get("/openapi.json")).json()
    for path in (
        "/api/v1/auth/register",
        "/api/v1/papers",
        "/api/v1/papers/search",
        "/api/v1/papers/ingest",
        "/api/v1/research/query",
        "/api/v1/experiments/compare",
    ):
        assert path in spec["paths"]
    assert (await client.get("/docs")).status_code == 200
