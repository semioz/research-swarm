from __future__ import annotations

import uuid

from tests.conftest import assert_error


async def test_create_list_get_delete_session(client, auth_headers):
    created = await client.post(
        "/api/v1/research/sessions", json={"title": "GRPO survey"}, headers=auth_headers
    )
    assert created.status_code == 201, created.text
    session = created.json()
    assert session["title"] == "GRPO survey"

    listing = (await client.get("/api/v1/research/sessions", headers=auth_headers)).json()
    assert listing["total"] == 1 and listing["items"][0]["id"] == session["id"]

    detail = await client.get(f"/api/v1/research/sessions/{session['id']}", headers=auth_headers)
    assert detail.status_code == 200
    assert detail.json()["messages"] == []

    deleted = await client.delete(
        f"/api/v1/research/sessions/{session['id']}", headers=auth_headers
    )
    assert deleted.status_code == 204
    missing = await client.get(f"/api/v1/research/sessions/{session['id']}", headers=auth_headers)
    assert_error(missing, 404, "NOT_FOUND")


async def test_session_default_title(client, auth_headers):
    created = await client.post("/api/v1/research/sessions", json={}, headers=auth_headers)
    assert created.json()["title"] == "Untitled research"


async def test_sessions_are_private(client, register_user):
    alice = await register_user("alice@example.com")
    bob = await register_user("bob@example.com")
    session = (
        await client.post(
            "/api/v1/research/sessions", json={"title": "x"}, headers=alice["headers"]
        )
    ).json()

    response = await client.get(
        f"/api/v1/research/sessions/{session['id']}", headers=bob["headers"]
    )
    assert_error(response, 404, "NOT_FOUND")
    listing = (await client.get("/api/v1/research/sessions", headers=bob["headers"])).json()
    assert listing["total"] == 0
    query = await client.post(
        "/api/v1/research/query",
        json={"query": "hello", "session_id": session["id"]},
        headers=bob["headers"],
    )
    assert_error(query, 404, "NOT_FOUND")


async def test_sync_query_creates_session_and_flagged_mock_answer(client, auth_headers):
    await client.post(
        "/api/v1/papers/ingest", json={"papers": [{"arxiv_id": "2402.03300"}]}, headers=auth_headers
    )
    response = await client.post(
        "/api/v1/research/query",
        json={"query": "What are the differences between GRPO and PPO?", "mode": "paper_analysis"},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"]["is_mock"] is True
    assert body["job"]["status"] == "succeeded"
    assert body["user_message"]["role"] == "user"

    answer = body["assistant_message"]
    assert answer["role"] == "assistant"
    assert "[MOCK RESPONSE]" in answer["content"]
    assert answer["metadata"]["provider"]["is_mock"] is True
    assert answer["metadata"]["steps"][0]["type"] == "plan"
    assert answer["citations"], "mock retrieval should cite the ingested paper"
    assert answer["citations"][0]["arxiv_id"] == "2402.03300"

    detail = (
        await client.get(f"/api/v1/research/sessions/{body['session_id']}", headers=auth_headers)
    ).json()
    assert detail["title"] == "What are the differences between GRPO and PPO?"
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]


async def test_query_appends_to_existing_session(client, auth_headers):
    session = (
        await client.post("/api/v1/research/sessions", json={"title": "s"}, headers=auth_headers)
    ).json()
    for question in ("first question", "second question"):
        response = await client.post(
            "/api/v1/research/query",
            json={"query": question, "session_id": session["id"]},
            headers=auth_headers,
        )
        assert response.status_code == 200, response.text
        assert response.json()["session_id"] == session["id"]
    detail = (
        await client.get(f"/api/v1/research/sessions/{session['id']}", headers=auth_headers)
    ).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]


async def test_background_query_returns_202_and_job_completes(client, auth_headers):
    response = await client.post(
        "/api/v1/research/query",
        json={
            "query": "Suggest experiments",
            "mode": "recommendation",
            "background": True,
            "experiment": {"project": "mock-entity/mock-grpo-vs-ppo"},
        },
        headers=auth_headers,
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["assistant_message"] is None
    assert body["job"]["status"] == "queued"

    job = (await client.get(f"/api/v1/jobs/{body['job']['id']}", headers=auth_headers)).json()
    assert job["status"] == "succeeded", job
    message_id = job["result"]["assistant_message_id"]
    detail = (
        await client.get(f"/api/v1/research/sessions/{body['session_id']}", headers=auth_headers)
    ).json()
    assistant = detail["messages"][-1]
    assert assistant["id"] == message_id
    assert any(s["name"] == "list_runs" for s in assistant["metadata"]["steps"])

    jobs = (await client.get("/api/v1/jobs", headers=auth_headers)).json()
    assert jobs["total"] == 1


async def test_query_validation(client, auth_headers):
    for payload in (
        {},
        {"query": "   "},
        {"query": "x" * 4001},
        {"query": "ok", "mode": "invalid"},
        {"query": "ok", "experiment": {"project": "no-slash"}},
        {"query": "ok", "session_id": "not-a-uuid"},
    ):
        response = await client.post("/api/v1/research/query", json=payload, headers=auth_headers)
        assert_error(response, 422, "VALIDATION_ERROR")


async def test_query_unknown_session(client, auth_headers):
    response = await client.post(
        "/api/v1/research/query",
        json={"query": "hello", "session_id": str(uuid.uuid4())},
        headers=auth_headers,
    )
    assert_error(response, 404, "NOT_FOUND")


async def test_jobs_are_private(client, register_user):
    alice = await register_user("alice@example.com")
    bob = await register_user("bob@example.com")
    body = (
        await client.post("/api/v1/research/query", json={"query": "hi"}, headers=alice["headers"])
    ).json()
    response = await client.get(f"/api/v1/jobs/{body['job']['id']}", headers=bob["headers"])
    assert_error(response, 404, "NOT_FOUND")
