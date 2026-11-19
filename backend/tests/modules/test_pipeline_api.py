"""Real provider through existing API, with HTTP fixtures and a throw-away database."""

from __future__ import annotations

import httpx
import pytest

from tests.modules.test_pipeline import ATOM, S2, SPEC, wire


@pytest.fixture
def settings_overrides():
    return {"paper_pipeline_provider": SPEC}


async def test_search_ingest_persist_chunks_and_mock_rag(app, client, auth_headers, pdf_bytes):
    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=ATOM)
        if request.url.host == "api.semanticscholar.org":
            return httpx.Response(200, json=S2)
        return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})

    pipeline = app.state.integrations.paper_pipeline
    try:
        await wire(pipeline, handler)
        response = await client.post(
            "/api/v1/papers/search",
            headers=auth_headers,
            json={
                "query": "GRPO reinforcement learning",
                "sources": ["arxiv"],
                "limit": 5,
                "year_from": 2024,
            },
        )
        assert response.status_code == 200, response.text
        search = response.json()
        assert search["provider"]["name"] == "arxiv-s2"
        assert search["provider"]["is_mock"] is False
        assert search["items"][0]["arxiv_id"] == "2402.03300"
        response = await client.post(
            "/api/v1/papers/ingest",
            headers=auth_headers,
            json={"papers": [{"arxiv_id": "2402.03300"}]},
        )
        assert response.status_code == 202, response.text
        ingest = response.json()
        job = (await client.get(f"/api/v1/jobs/{ingest['job']['id']}", headers=auth_headers)).json()
        assert job["status"] == "succeeded", job
        paper_id = ingest["items"][0]["paper_id"]
        paper = (await client.get(f"/api/v1/papers/{paper_id}", headers=auth_headers)).json()
        assert paper["chunk_count"] > 0
        assert paper["embedded_chunk_count"] == 0  # Retrieval provider is still mock.
        chunks = (
            await client.get(f"/api/v1/papers/{paper_id}/chunks", headers=auth_headers)
        ).json()
        assert chunks["total"] == paper["chunk_count"]
        assert "Scientific content" in " ".join(c["content"] for c in chunks["items"])
        assert chunks["items"][0]["metadata"]["page_start"] == 1
    finally:
        await pipeline.aclose()


async def test_combined_search_degrades_but_s2_only_retains_502(app, client, auth_headers):
    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=ATOM)
        return httpx.Response(429, headers={"Retry-After": "60"})

    pipeline = app.state.integrations.paper_pipeline
    try:
        await wire(pipeline, handler)
        response = await client.post(
            "/api/v1/papers/search",
            headers=auth_headers,
            json={
                "query": "GRPO",
                "sources": ["arxiv", "semantic_scholar"],
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["provider"]["is_mock"] is False
        assert (
            response.json()["items"][0]["metadata"]["search_warnings"][0]["source"]
            == "semantic_scholar"
        )
        response = await client.post(
            "/api/v1/papers/search",
            headers=auth_headers,
            json={
                "query": "GRPO",
                "sources": ["semantic_scholar"],
            },
        )
        assert response.status_code == 502, response.text
        assert response.json()["error"]["code"] == "INTEGRATION_ERROR"
    finally:
        await pipeline.aclose()
