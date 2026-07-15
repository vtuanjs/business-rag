"""API tests for the `/admin` prompts surface (`api.admin`): a read-only
mirror of `data/prompts/*.yaml` (`just sync-prompts`) — no live model calls,
no real Postgres, same rule the rest of the suite follows."""

from storages.postgres.models import SyncedPrompt
from storages.postgres.store import PostgresPromptCatalogStore


async def _seed_prompt(session_factory, *, name="hint", prompt="be helpful", content_hash=""):
    async with session_factory() as session:
        store = PostgresPromptCatalogStore(session)
        await store.upsert_prompt(
            SyncedPrompt(
                name=name,
                description="Progressive hints",
                prompt=prompt,
                content_hash=content_hash,
            )
        )


class TestPrompts:
    async def test_list_prompts_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/prompts", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_prompts_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_prompt(db_session_factory)
        response = await client.get("/admin/prompts", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body) == 1
        assert body[0]["name"] == "hint"
        assert "prompt" not in body[0]

    async def test_get_prompt_returns_full_text(self, client, admin_headers, db_session_factory):
        await _seed_prompt(db_session_factory, prompt="the full prompt text")
        response = await client.get("/admin/prompts/hint", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert body["prompt"] == "the full prompt text"

    async def test_get_missing_prompt_404s(self, client, admin_headers):
        response = await client.get("/admin/prompts/does-not-exist", headers=admin_headers)
        assert response.status_code == 404

    async def test_list_versions_returns_prior_content(
        self, client, admin_headers, db_session_factory
    ):
        await _seed_prompt(db_session_factory, prompt="v1", content_hash="h1")
        await _seed_prompt(db_session_factory, prompt="v2", content_hash="h2")
        response = await client.get("/admin/prompts/hint/versions", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body) == 1
        assert body[0]["prompt"] == "v1"
        assert body[0]["content_hash"] == "h1"

    async def test_list_versions_missing_prompt_404s(self, client, admin_headers):
        response = await client.get("/admin/prompts/does-not-exist/versions", headers=admin_headers)
        assert response.status_code == 404
