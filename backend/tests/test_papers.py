from __future__ import annotations

import uuid

from tests.conftest import assert_error


async def _ingest(client, headers, refs, force=False):
    response = await client.post(
        "/api/v1/papers/ingest", json={"papers": refs, "force": force}, headers=headers
    )
    assert response.status_code == 202, response.text
    return response.json()


async def test_list_papers_empty(client, auth_headers):
    response = await client.get("/api/v1/papers", headers=auth_headers)
    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0, "page": 1, "page_size": 20}


async def test_search_returns_flagged_mock_results(client, auth_headers):
    response = await client.post(
        "/api/v1/papers/search", json={"query": "GRPO advances", "limit": 2}, headers=auth_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == {
        "integration": "paper_pipeline",
        "name": "mock",
        "is_mock": True,
        "available": True,
    }
    assert body["total"] == 2
    for item in body["items"]:
        assert item["title"].startswith("[MOCK]")
        assert item["source"] == "mock"
        assert item["paper_id"] is None


async def test_search_validation(client, auth_headers):
    response = await client.post("/api/v1/papers/search", json={"query": "x"}, headers=auth_headers)
    assert_error(response, 422, "VALIDATION_ERROR")
    response = await client.post(
        "/api/v1/papers/search",
        json={"query": "valid query", "sources": ["google"]},
        headers=auth_headers,
    )
    assert_error(response, 422, "VALIDATION_ERROR")
    response = await client.post(
        "/api/v1/papers/search",
        json={"query": "valid query", "year_from": 2024, "year_to": 2020},
        headers=auth_headers,
    )
    assert_error(response, 400, "BAD_REQUEST")


async def test_ingest_stores_paper_and_chunks(client, auth_headers):
    body = await _ingest(client, auth_headers, [{"arxiv_id": "2402.03300"}])
    assert body["provider"]["is_mock"] is True
    assert body["items"][0]["action"] == "queued"
    paper_id = body["items"][0]["paper_id"]

    # Background task has completed by the time the ASGI call returns in tests.
    job = (await client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth_headers)).json()
    assert job["status"] == "succeeded", job
    assert job["job_type"] == "paper_ingest"
    assert job["result"]["succeeded"] == 1

    paper = (await client.get(f"/api/v1/papers/{paper_id}", headers=auth_headers)).json()
    assert paper["processing_status"] == "ready"
    assert paper["arxiv_id"] == "2402.03300"
    assert paper["source"] == "mock"
    assert paper["title"].startswith("[MOCK]")
    assert paper["chunk_count"] == 3
    assert paper["embedded_chunk_count"] == 0

    chunks = (await client.get(f"/api/v1/papers/{paper_id}/chunks", headers=auth_headers)).json()
    assert chunks["total"] == 3
    assert [c["chunk_index"] for c in chunks["items"]] == [0, 1, 2]
    assert chunks["items"][0]["metadata"]["section"] == "Introduction"
    assert chunks["items"][0]["has_embedding"] is False

    listing = (await client.get("/api/v1/papers?status=ready", headers=auth_headers)).json()
    assert listing["total"] == 1

    search = await client.post(
        "/api/v1/papers/search", json={"query": "anything"}, headers=auth_headers
    )
    assert search.status_code == 200


async def test_ingest_skips_already_ready_unless_forced(client, auth_headers):
    first = await _ingest(client, auth_headers, [{"arxiv_id": "2401.00001"}])
    second = await _ingest(client, auth_headers, [{"arxiv_id": "2401.00001"}])
    assert second["items"][0]["action"] == "skipped"
    assert second["items"][0]["reason"] == "already_ingested"
    assert second["items"][0]["paper_id"] == first["items"][0]["paper_id"]
    assert second["job"]["status"] == "succeeded"

    forced = await _ingest(client, auth_headers, [{"arxiv_id": "2401.00001"}], force=True)
    assert forced["items"][0]["action"] == "queued"


async def test_ingest_dedupes_within_request(client, auth_headers):
    body = await _ingest(
        client, auth_headers, [{"arxiv_id": "2401.00002"}, {"arxiv_id": "2401.00002"}]
    )
    assert [i["action"] for i in body["items"]] == ["queued", "skipped"]
    assert body["items"][1]["reason"] == "duplicate_in_request"


async def test_ingest_validation(client, auth_headers):
    response = await client.post("/api/v1/papers/ingest", json={"papers": []}, headers=auth_headers)
    assert_error(response, 422, "VALIDATION_ERROR")
    response = await client.post(
        "/api/v1/papers/ingest", json={"papers": [{"arxiv_id": "  "}]}, headers=auth_headers
    )
    assert_error(response, 422, "VALIDATION_ERROR")
    response = await client.post(
        "/api/v1/papers/ingest", json={"papers": [{"doi": "x"}] * 21}, headers=auth_headers
    )
    assert_error(response, 422, "VALIDATION_ERROR")


async def test_get_paper_not_found_and_bad_id(client, auth_headers):
    response = await client.get(f"/api/v1/papers/{uuid.uuid4()}", headers=auth_headers)
    assert_error(response, 404, "NOT_FOUND")
    response = await client.get("/api/v1/papers/not-a-uuid", headers=auth_headers)
    assert_error(response, 422, "VALIDATION_ERROR")
    response = await client.get(f"/api/v1/papers/{uuid.uuid4()}/chunks", headers=auth_headers)
    assert_error(response, 404, "NOT_FOUND")


async def test_list_papers_pagination_and_text_filter(client, auth_headers):
    await _ingest(
        client,
        auth_headers,
        [{"arxiv_id": f"2401.1000{i}"} for i in range(3)],
    )
    page = (await client.get("/api/v1/papers?page=1&page_size=2", headers=auth_headers)).json()
    assert page["total"] == 3 and len(page["items"]) == 2
    page2 = (await client.get("/api/v1/papers?page=2&page_size=2", headers=auth_headers)).json()
    assert len(page2["items"]) == 1
    filtered = (await client.get("/api/v1/papers?q=2401.10001", headers=auth_headers)).json()
    assert filtered["total"] == 1
    none = (await client.get("/api/v1/papers?q=100%25_", headers=auth_headers)).json()
    assert none["total"] == 0
    bad = await client.get("/api/v1/papers?page_size=1000", headers=auth_headers)
    assert_error(bad, 422, "VALIDATION_ERROR")


async def test_retrieval_search_over_ingested_chunks(client, auth_headers):
    body = await _ingest(client, auth_headers, [{"arxiv_id": "2402.03300"}])
    paper_id = body["items"][0]["paper_id"]
    response = await client.post(
        "/api/v1/retrieval/search",
        json={"query": "group relative policy optimization GRPO", "top_k": 2},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["provider"]["is_mock"] is True
    assert 1 <= len(result["items"]) <= 2
    top = result["items"][0]
    assert top["paper_id"] == paper_id
    assert top["citation"]["ref"] == 1
    assert top["citation"]["arxiv_id"] == "2402.03300"
    assert top["metadata"]["section"] == "Method"
