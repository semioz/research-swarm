from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt

from tests.conftest import assert_error

SECRET = "test-secret-key-that-is-long-enough-for-hs256"


async def test_register_returns_token_and_user(client):
    response = await client.post(
        "/api/v1/auth/register",
        json={"email": "Bob@Example.com", "password": "s3cure-password", "full_name": "Bob"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0
    assert body["user"]["email"] == "bob@example.com"  # normalized
    assert "password" not in response.text and "password_hash" not in body["user"]


async def test_register_duplicate_email_conflicts(client, register_user):
    await register_user("dup@example.com")
    response = await client.post(
        "/api/v1/auth/register", json={"email": "DUP@example.com", "password": "another-pass"}
    )
    assert_error(response, 409, "EMAIL_ALREADY_REGISTERED")


async def test_register_validation_does_not_echo_password(client):
    response = await client.post(
        "/api/v1/auth/register", json={"email": "not-an-email", "password": "zq9xk"}
    )
    error = assert_error(response, 422, "VALIDATION_ERROR")
    fields = {tuple(d["loc"]) for d in error["details"]}
    assert ("body", "email") in fields and ("body", "password") in fields
    assert "zq9xk" not in response.text


async def test_login_and_me(client, register_user):
    await register_user("carol@example.com", "carol-password")
    login = await client.post(
        "/api/v1/auth/login", json={"email": "carol@example.com", "password": "carol-password"}
    )
    assert login.status_code == 200, login.text
    token = login.json()["access_token"]

    me = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "carol@example.com"


async def test_login_wrong_password(client, register_user):
    await register_user("dave@example.com", "dave-password")
    response = await client.post(
        "/api/v1/auth/login", json={"email": "dave@example.com", "password": "wrong-password"}
    )
    assert_error(response, 401, "INVALID_CREDENTIALS")


async def test_login_unknown_email(client):
    response = await client.post(
        "/api/v1/auth/login", json={"email": "nobody@example.com", "password": "whatever-123"}
    )
    assert_error(response, 401, "INVALID_CREDENTIALS")


async def test_me_requires_token(client):
    response = await client.get("/api/v1/auth/me")
    assert_error(response, 401, "UNAUTHORIZED")
    assert response.headers["www-authenticate"] == "Bearer"


async def test_me_rejects_garbage_token(client):
    response = await client.get("/api/v1/auth/me", headers={"Authorization": "Bearer nope"})
    assert_error(response, 401, "INVALID_TOKEN")


async def test_me_rejects_expired_token(client, register_user):
    user = (await register_user())["user"]
    expired = jwt.encode(
        {
            "sub": user["id"],
            "type": "access",
            "iat": datetime.now(UTC) - timedelta(hours=2),
            "exp": datetime.now(UTC) - timedelta(hours=1),
        },
        SECRET,
        algorithm="HS256",
    )
    response = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert_error(response, 401, "TOKEN_EXPIRED")


async def test_me_rejects_token_signed_with_other_key(client, register_user):
    user = (await register_user())["user"]
    forged = jwt.encode(
        {"sub": user["id"], "type": "access", "exp": datetime.now(UTC) + timedelta(hours=1)},
        "a-different-secret-key-of-sufficient-length",
        algorithm="HS256",
    )
    response = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged}"})
    assert_error(response, 401, "INVALID_TOKEN")


async def test_token_for_deleted_user_is_rejected(client):
    ghost = jwt.encode(
        {"sub": str(uuid.uuid4()), "type": "access", "exp": datetime.now(UTC) + timedelta(hours=1)},
        SECRET,
        algorithm="HS256",
    )
    response = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {ghost}"})
    assert_error(response, 401, "INVALID_TOKEN")


async def test_protected_endpoints_require_auth(client):
    for method, path in [
        ("GET", "/api/v1/papers"),
        ("POST", "/api/v1/papers/search"),
        ("GET", "/api/v1/research/sessions"),
        ("POST", "/api/v1/research/query"),
        ("GET", "/api/v1/experiments/projects"),
        ("GET", "/api/v1/jobs"),
    ]:
        response = await client.request(method, path, json={})
        assert response.status_code == 401, (method, path, response.text)
