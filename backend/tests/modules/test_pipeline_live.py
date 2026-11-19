"""Opt-in live smoke tests; API test uses only a disposable local SQLite database."""

from __future__ import annotations

import os

import pytest

from app.core.config import Settings
from app.integrations.base import ProviderContext
from app.integrations.paper_pipeline.base import PaperReference, PaperSearchQuery
from app.integrations.registry import load_provider

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_PIPELINE_LIVE") != "1",
    reason="Set RUN_PIPELINE_LIVE=1 for real API requests",
)
SPEC = "app.modules.pipeline.service:ArxivS2PipelineService"


@pytest.fixture
async def live_pipeline():
    pipeline = load_provider("paper_pipeline", SPEC, ProviderContext(Settings(), None))
    yield pipeline
    await pipeline.aclose()


async def test_live_arxiv_search(live_pipeline):
    papers = await live_pipeline.search(
        PaperSearchQuery(
            query="GRPO reinforcement learning",
            sources=["arxiv"],
            limit=5,
            year_from=2024,
        )
    )
    assert papers
    assert all(p.arxiv_id and p.title and p.source == "arxiv" for p in papers)
    assert all(p.publication_date and p.publication_date.year >= 2024 for p in papers)
    assert not live_pipeline.info().is_mock
    for paper in papers:
        print(paper.arxiv_id, paper.title)


async def test_live_semantic_scholar_search(live_pipeline):
    papers = await live_pipeline.search(
        PaperSearchQuery(
            query="GRPO reinforcement learning",
            sources=["semantic_scholar"],
            limit=5,
            year_from=2024,
        )
    )
    assert papers
    assert all(p.semantic_scholar_id and p.title for p in papers)
    for paper in papers:
        print(paper.semantic_scholar_id, paper.title)


async def test_live_pdf_ingestion(live_pipeline):
    result = await live_pipeline.fetch_and_process(PaperReference(arxiv_id="2402.03300"))
    assert result.chunks
    assert sum(len(c.content) for c in result.chunks) > 1000
    print(result.paper.title, len(result.chunks), result.paper.metadata["page_count"])


async def test_live_api_search_and_ingest_with_temporary_sqlite(tmp_path):
    """Exercise unchanged endpoints against live sources without a running DB server."""
    import httpx

    from app.main import create_app
    from tests.conftest import make_settings, prepare_database

    settings = make_settings(
        f"sqlite+aiosqlite:///{tmp_path / 'live_pipeline.db'}", paper_pipeline_provider=SPEC
    )
    application = create_app(settings)
    try:
        await prepare_database(application.state.engine)
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            registration = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "pipeline-smoke@example.com",
                    "password": "local-smoke-password-123",
                },
            )
            assert registration.status_code == 201, registration.text
            headers = {"Authorization": f"Bearer {registration.json()['access_token']}"}
            search = await client.post(
                "/api/v1/papers/search",
                headers=headers,
                json={
                    "query": "GRPO reinforcement learning",
                    "sources": ["arxiv"],
                    "limit": 5,
                    "year_from": 2024,
                },
            )
            assert search.status_code == 200, search.text
            found = search.json()
            assert found["items"] and found["provider"]["is_mock"] is False
            assert all(p["source"] == "arxiv" for p in found["items"])
            response = await client.post(
                "/api/v1/papers/ingest",
                headers=headers,
                json={"papers": [{"arxiv_id": "2402.03300"}]},
            )
            assert response.status_code == 202, response.text
            ingest = response.json()
            job = (await client.get(f"/api/v1/jobs/{ingest['job']['id']}", headers=headers)).json()
            assert job["status"] == "succeeded", job
            paper_id = ingest["items"][0]["paper_id"]
            paper = (await client.get(f"/api/v1/papers/{paper_id}", headers=headers)).json()
            chunks = (await client.get(f"/api/v1/papers/{paper_id}/chunks", headers=headers)).json()
            assert "DeepSeekMath" in paper["title"]
            assert paper["chunk_count"] > 0 and chunks["items"]
            assert all(c["metadata"]["token_count"] > 0 for c in chunks["items"])
            assert application.state.integrations.retrieval.info().is_mock is True
            assert paper["embedded_chunk_count"] == 0
            print(
                {
                    "search_count": found["total"],
                    "provider": found["provider"],
                    "paper": paper["title"],
                    "chunks": paper["chunk_count"],
                    "embedded_chunks": paper["embedded_chunk_count"],
                    "job": job["status"],
                }
            )
    finally:
        await application.state.integrations.aclose()
        await application.state.engine.dispose()
