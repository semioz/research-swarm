"""Provider loading, disabled/production behaviour and integration error mapping."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from app.integrations.base import ProviderContext
from app.integrations.registry import ProviderConfigError, build_integrations, load_provider
from app.main import create_app
from tests.conftest import assert_error, make_settings, prepare_database
from tests.fake_providers import EchoAgent


async def _client_for(database_url: str, **overrides):
    application = create_app(make_settings(database_url, **overrides))
    await prepare_database(application.state.engine)
    transport = httpx.ASGITransport(app=application)
    return application, httpx.AsyncClient(transport=transport, base_url="http://t")


async def _register(client: httpx.AsyncClient) -> dict[str, str]:
    response = await client.post(
        "/api/v1/auth/register", json={"email": "x@example.com", "password": "password-123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


# --- provider loading ---------------------------------------------------------------------


def test_default_providers_are_mock_outside_production(tmp_path):
    settings = make_settings(
        "sqlite+aiosqlite:///x.db",
        paper_pipeline_provider="",
        retrieval_provider="",
        agent_provider="",
        experiment_provider="",
    )
    integrations = build_integrations(settings, session_factory=None)  # type: ignore[arg-type]
    assert all(info.is_mock for info in integrations.describe())


def test_production_defaults_to_disabled_and_rejects_mock():
    settings = make_settings(
        "sqlite+aiosqlite:///x.db",
        app_env="production",
        jwt_secret_key="a-real-production-secret-value-0123456789",
        paper_pipeline_provider="",
        retrieval_provider="",
        agent_provider="",
        experiment_provider="",
    )
    integrations = build_integrations(settings, session_factory=None)  # type: ignore[arg-type]
    assert [i.available for i in integrations.describe()] == [False] * 4
    assert {i.name for i in integrations.describe()} == {"disabled"}

    with pytest.raises(ValidationError, match="AGENT_PROVIDER=mock"):
        make_settings(
            "sqlite+aiosqlite:///x.db",
            app_env="production",
            jwt_secret_key="a-real-production-secret-value-0123456789",
            paper_pipeline_provider="disabled",
            retrieval_provider="disabled",
            agent_provider="mock",
            experiment_provider="disabled",
        )


def test_production_requires_real_jwt_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        make_settings(
            "sqlite+aiosqlite:///x.db",
            app_env="production",
            jwt_secret_key="change-me-in-production-please-use-a-long-random-string",
            paper_pipeline_provider="disabled",
            retrieval_provider="disabled",
            agent_provider="disabled",
            experiment_provider="disabled",
        )


def test_dotted_path_provider_is_loaded():
    context = ProviderContext(
        settings=make_settings("sqlite+aiosqlite:///x.db"), session_factory=None
    )  # type: ignore[arg-type]
    service = load_provider("agent", "tests.fake_providers:EchoAgent", context)
    assert isinstance(service, EchoAgent)
    assert service.info().name == "echo" and service.info().is_mock is False


@pytest.mark.parametrize(
    "spec",
    [
        "tests.fake_providers",  # missing ':Class'
        "tests.does_not_exist:Thing",
        "tests.fake_providers:Missing",
        "tests.fake_providers:not_a_service",  # wrong return type
        "tests.fake_providers:FailingPipeline",  # wrong base class for 'agent'
    ],
)
def test_bad_provider_specs_fail_fast(spec):
    context = ProviderContext(
        settings=make_settings("sqlite+aiosqlite:///x.db"), session_factory=None
    )  # type: ignore[arg-type]
    with pytest.raises(ProviderConfigError):
        load_provider("agent", spec, context)


# --- disabled integrations -> 503 ----------------------------------------------------------


async def test_disabled_integrations_return_503(database_url):
    application, client = await _client_for(
        database_url,
        paper_pipeline_provider="disabled",
        retrieval_provider="disabled",
        agent_provider="disabled",
        experiment_provider="disabled",
    )
    async with client:
        headers = await _register(client)
        calls = [
            ("POST", "/api/v1/papers/search", {"query": "grpo"}),
            ("POST", "/api/v1/papers/ingest", {"papers": [{"arxiv_id": "2402.03300"}]}),
            ("POST", "/api/v1/retrieval/search", {"query": "grpo"}),
            ("POST", "/api/v1/research/query", {"query": "grpo"}),
            ("GET", "/api/v1/experiments/projects", None),
            ("GET", "/api/v1/experiments/runs?project=a/b", None),
            ("POST", "/api/v1/experiments/compare", {"project": "a/b", "run_ids": ["x", "y"]}),
        ]
        for method, path, payload in calls:
            response = await client.request(method, path, json=payload, headers=headers)
            error = assert_error(response, 503, "INTEGRATION_UNAVAILABLE")
            assert error["details"]["integration"]

        # Nothing was persisted by the rejected calls.
        assert (await client.get("/api/v1/papers", headers=headers)).json()["total"] == 0
        assert (await client.get("/api/v1/research/sessions", headers=headers)).json()["total"] == 0

        ready = (await client.get("/ready")).json()
        assert ready["status"] == "ready"  # disabled integrations don't make the API unready
        assert all(not i["available"] for i in ready["integrations"])
    await application.state.engine.dispose()


# --- agent failures ------------------------------------------------------------------------


async def test_agent_crash_maps_to_502_without_leaking(database_url):
    application, client = await _client_for(
        database_url, agent_provider="tests.fake_providers:FailingAgent"
    )
    async with client:
        headers = await _register(client)
        response = await client.post("/api/v1/research/query", json={"query": "q"}, headers=headers)
        error = assert_error(response, 502, "INTEGRATION_ERROR")
        assert "sk-should-not-leak" not in response.text
        job_id, session_id = error["details"]["job_id"], error["details"]["session_id"]

        job = (await client.get(f"/api/v1/jobs/{job_id}", headers=headers)).json()
        assert job["status"] == "failed"
        assert job["error"].startswith("INTEGRATION_ERROR")
        session = (
            await client.get(f"/api/v1/research/sessions/{session_id}", headers=headers)
        ).json()
        assert [m["role"] for m in session["messages"]] == ["user"]
    await application.state.engine.dispose()


async def test_agent_upstream_error_message_is_preserved(database_url):
    application, client = await _client_for(
        database_url, agent_provider="tests.fake_providers:UpstreamErrorAgent"
    )
    async with client:
        headers = await _register(client)
        response = await client.post("/api/v1/research/query", json={"query": "q"}, headers=headers)
        error = assert_error(response, 502, "INTEGRATION_ERROR")
        assert error["message"] == "LLM provider returned 429"
    await application.state.engine.dispose()


async def test_agent_timeout_maps_to_504(database_url):
    application, client = await _client_for(
        database_url,
        agent_provider="tests.fake_providers:SlowAgent",
        agent_timeout_seconds=0.2,
    )
    async with client:
        headers = await _register(client)
        response = await client.post("/api/v1/research/query", json={"query": "q"}, headers=headers)
        assert_error(response, 504, "INTEGRATION_TIMEOUT")
    await application.state.engine.dispose()


async def test_backend_sends_history_and_context_to_agent(database_url):
    application, client = await _client_for(
        database_url, agent_provider="tests.fake_providers:EchoAgent"
    )
    async with client:
        headers = await _register(client)
        first = (
            await client.post("/api/v1/research/query", json={"query": "first"}, headers=headers)
        ).json()
        assert first["assistant_message"]["content"] == "echo: first [1]"
        assert first["assistant_message"]["citations"][0]["arxiv_id"] == "2402.03300"
        assert first["provider"]["name"] == "echo"

        await client.post(
            "/api/v1/research/query",
            json={
                "query": "second",
                "session_id": first["session_id"],
                "mode": "experiment_analysis",
                "experiment": {"project": "team/proj", "run_ids": ["abc"]},
            },
            headers=headers,
        )
        sent = EchoAgent.last_request
        assert sent is not None
        assert sent.query == "second"
        assert sent.mode == "experiment_analysis"
        assert [(t.role, t.content) for t in sent.history] == [
            ("user", "first"),
            ("assistant", "echo: first [1]"),
        ]
        assert sent.experiment is not None and sent.experiment.run_ids == ["abc"]
    await application.state.engine.dispose()


# --- pipeline failure during ingestion ------------------------------------------------------


async def test_failed_ingestion_marks_paper_and_job_failed(database_url):
    application, client = await _client_for(
        database_url, paper_pipeline_provider="tests.fake_providers:FailingPipeline"
    )
    async with client:
        headers = await _register(client)
        body = (
            await client.post(
                "/api/v1/papers/ingest",
                json={"papers": [{"arxiv_id": "2402.03300"}]},
                headers=headers,
            )
        ).json()
        job = (await client.get(f"/api/v1/jobs/{body['job']['id']}", headers=headers)).json()
        assert job["status"] == "failed"
        assert job["result"]["failed"] == 1
        paper = (
            await client.get(f"/api/v1/papers/{body['items'][0]['paper_id']}", headers=headers)
        ).json()
        assert paper["processing_status"] == "failed"
        assert "arXiv returned 503" in paper["processing_error"]

        # A failed paper is re-queued by a new ingest request without `force`.
        retry = (
            await client.post(
                "/api/v1/papers/ingest",
                json={"papers": [{"arxiv_id": "2402.03300"}]},
                headers=headers,
            )
        ).json()
        assert retry["items"][0]["action"] == "queued"
    await application.state.engine.dispose()
