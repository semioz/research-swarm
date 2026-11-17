from __future__ import annotations

from tests.conftest import assert_error

PROJECT = "mock-entity/mock-grpo-vs-ppo"


async def test_list_projects(client, auth_headers):
    response = await client.get("/api/v1/experiments/projects", headers=auth_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"]["is_mock"] is True
    assert body["items"][0]["path"] == PROJECT


async def test_list_runs_and_filter(client, auth_headers):
    response = await client.get(
        "/api/v1/experiments/runs", params={"project": PROJECT}, headers=auth_headers
    )
    assert response.status_code == 200, response.text
    runs = response.json()["items"]
    assert len(runs) == 3
    assert all(r["name"].startswith("[MOCK]") for r in runs)
    assert "history" not in runs[0]

    finished = await client.get(
        "/api/v1/experiments/runs",
        params={"project": PROJECT, "state": "finished"},
        headers=auth_headers,
    )
    assert len(finished.json()["items"]) == 2


async def test_runs_require_valid_project(client, auth_headers):
    response = await client.get("/api/v1/experiments/runs", headers=auth_headers)
    assert_error(response, 422, "VALIDATION_ERROR")
    response = await client.get(
        "/api/v1/experiments/runs", params={"project": "bad project"}, headers=auth_headers
    )
    assert_error(response, 422, "VALIDATION_ERROR")


async def test_get_run_with_history(client, auth_headers):
    response = await client.get(
        "/api/v1/experiments/runs/mockgrpo1",
        params={"project": PROJECT, "metric_keys": ["reward"]},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    run = response.json()["run"]
    assert run["id"] == "mockgrpo1"
    assert set(run["history"]) == {"reward"}
    assert run["history"]["reward"][0] == {"step": 0, "value": 0.0}


async def test_get_unknown_run(client, auth_headers):
    response = await client.get(
        "/api/v1/experiments/runs/nope", params={"project": PROJECT}, headers=auth_headers
    )
    assert_error(response, 404, "NOT_FOUND")


async def test_compare_runs(client, auth_headers):
    response = await client.post(
        "/api/v1/experiments/compare",
        json={"project": PROJECT, "run_ids": ["mockppo1", "mockgrpo1"], "metric_keys": ["loss"]},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    comparison = response.json()["comparison"]
    assert set(comparison["config_diff"]) == {"algorithm", "learning_rate", "kl_coef", "group_size"}
    assert "batch_size" not in comparison["config_diff"]
    assert set(comparison["metrics"]["loss"]) == {"mockppo1", "mockgrpo1"}
    assert comparison["summary"].startswith("[MOCK]")


async def test_compare_validation(client, auth_headers):
    for payload in (
        {"project": PROJECT, "run_ids": ["only-one"]},
        {"project": PROJECT, "run_ids": ["a", "a"]},
        {"project": PROJECT, "run_ids": [f"r{i}" for i in range(11)]},
        {"project": "nope", "run_ids": ["a", "b"]},
    ):
        response = await client.post(
            "/api/v1/experiments/compare", json=payload, headers=auth_headers
        )
        assert_error(response, 422, "VALIDATION_ERROR")


async def test_connections_crud(client, auth_headers):
    payload = {"entity": "my-team", "project": "grpo-runs", "display_name": "GRPO runs"}
    created = await client.post(
        "/api/v1/experiments/connections", json=payload, headers=auth_headers
    )
    assert created.status_code == 201, created.text
    connection = created.json()
    assert connection["path"] == "my-team/grpo-runs"
    assert connection["provider"] == "wandb"

    duplicate = await client.post(
        "/api/v1/experiments/connections", json=payload, headers=auth_headers
    )
    assert_error(duplicate, 409, "CONNECTION_EXISTS")

    listing = await client.get("/api/v1/experiments/connections", headers=auth_headers)
    assert [c["id"] for c in listing.json()] == [connection["id"]]

    deleted = await client.delete(
        f"/api/v1/experiments/connections/{connection['id']}", headers=auth_headers
    )
    assert deleted.status_code == 204
    again = await client.delete(
        f"/api/v1/experiments/connections/{connection['id']}", headers=auth_headers
    )
    assert_error(again, 404, "NOT_FOUND")
