"""Auth endpoint tests: register/login/me against an in-memory DB (see
conftest.py) — no real Postgres, no network."""


async def test_register_returns_public_user(client):
    response = await client.post(
        "/auth/register", json={"email": "new@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["email"] == "new@example.com"
    assert "id" in body
    assert "password" not in body


async def test_register_duplicate_email_is_rejected(client):
    payload = {"email": "dup@example.com", "password": "password123"}
    first = await client.post("/auth/register", json=payload)
    second = await client.post("/auth/register", json=payload)
    assert first.status_code == 200
    assert second.status_code == 409


async def test_login_wrong_password_is_rejected(client):
    await client.post(
        "/auth/register", json={"email": "wrong@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "wrong@example.com", "password": "not-the-password"}
    )
    assert response.status_code == 401


async def test_login_correct_credentials_returns_a_token(client):
    await client.post(
        "/auth/register", json={"email": "right@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "right@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]


async def test_me_requires_a_token(client):
    response = await client.get("/auth/me")
    assert response.status_code == 401


async def test_me_returns_the_authenticated_user(client, auth_headers):
    response = await client.get("/auth/me", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["email"] == "student@example.com"


async def test_login_sets_a_refresh_token_cookie(client):
    await client.post(
        "/auth/register", json={"email": "cookie@example.com", "password": "password123"}
    )
    response = await client.post(
        "/auth/login", json={"email": "cookie@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    assert "refresh_token" in response.cookies


async def test_refresh_without_a_cookie_is_rejected(client):
    response = await client.post("/auth/refresh")
    assert response.status_code == 401


async def test_refresh_returns_a_new_access_token(client):
    await client.post(
        "/auth/register", json={"email": "refresh@example.com", "password": "password123"}
    )
    await client.post(
        "/auth/login", json={"email": "refresh@example.com", "password": "password123"}
    )
    response = await client.post("/auth/refresh")
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]

    me = await client.get("/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == "refresh@example.com"


async def test_refresh_rotates_the_cookie_and_invalidates_the_old_one(client):
    await client.post(
        "/auth/register", json={"email": "rotate@example.com", "password": "password123"}
    )
    await client.post(
        "/auth/login", json={"email": "rotate@example.com", "password": "password123"}
    )
    old_refresh_token = client.cookies["refresh_token"]

    first = await client.post("/auth/refresh")
    assert first.status_code == 200
    assert client.cookies["refresh_token"] != old_refresh_token

    client.cookies.set("refresh_token", old_refresh_token)
    replay = await client.post("/auth/refresh")
    assert replay.status_code == 401


async def test_refresh_with_a_garbage_cookie_is_rejected(client):
    client.cookies.set("refresh_token", "not-a-jwt")
    response = await client.post("/auth/refresh")
    assert response.status_code == 401


async def test_logout_revokes_the_refresh_token_and_clears_the_cookie(client):
    await client.post(
        "/auth/register", json={"email": "logout@example.com", "password": "password123"}
    )
    await client.post(
        "/auth/login", json={"email": "logout@example.com", "password": "password123"}
    )
    refresh_token = client.cookies["refresh_token"]

    logout = await client.post("/auth/logout")
    assert logout.status_code == 204
    assert "refresh_token" not in client.cookies

    client.cookies.set("refresh_token", refresh_token)
    replay = await client.post("/auth/refresh")
    assert replay.status_code == 401
