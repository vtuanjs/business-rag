"""Tests for `prompts.loader` (reads `data/prompts/*.yaml`) and
`prompts.catalog.sync_prompts`'s DB mirror — in-memory SQLite, no real
Postgres, same rule the rest of the storage-layer tests follow."""

import pytest

from prompts.catalog import prompt_content_hash, sync_prompts
from prompts.loader import PROMPTS_DIR, PromptSpec, all_prompts, load_prompt
from storages.postgres.store import PostgresPromptCatalogStore


class TestLoader:
    def test_all_prompts_match_their_filenames(self):
        specs = all_prompts()
        assert {p.stem for p in PROMPTS_DIR.glob("*.yaml")} == {spec.name for spec in specs}

    def test_load_prompt_returns_nonempty_text(self):
        for spec in all_prompts():
            loaded = load_prompt(spec.name)
            assert loaded.name == spec.name
            assert loaded.prompt.strip()
            assert loaded.description.strip()

    def test_load_prompt_is_cached(self):
        assert load_prompt("chat") is load_prompt("chat")


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresPromptCatalogStore(session)


def _spec(name: str, prompt: str = "text") -> PromptSpec:
    return PromptSpec(name=name, description="desc", prompt=prompt)


class TestSyncPrompts:
    async def test_sync_upserts_every_prompt(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        specs = [_spec("a"), _spec("b")]
        result = await sync_prompts(specs)
        assert result.upserted == 2
        assert result.skipped == 0
        assert result.pruned == 0
        hashes = await store.get_content_hashes()
        assert set(hashes) == {"a", "b"}

    async def test_sync_skips_unchanged_prompts(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        specs = [_spec("a"), _spec("b")]
        await sync_prompts(specs)
        result = await sync_prompts(specs)
        assert result.upserted == 0
        assert result.skipped == 2

    async def test_sync_rewrites_changed_prompts(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_prompts([_spec("a", prompt="v1")])
        result = await sync_prompts([_spec("a", prompt="v2")])
        assert result.upserted == 1
        stored = await store.get_prompt("a")
        assert stored.prompt == "v2"

    async def test_sync_archives_previous_version_on_change(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_prompts([_spec("a", prompt="v1")])
        await sync_prompts([_spec("a", prompt="v2")])
        await sync_prompts([_spec("a", prompt="v3")])
        versions = await store.list_versions("a")
        assert [v.prompt for v in versions] == ["v2", "v1"]

    async def test_sync_creates_no_version_on_first_insert(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_prompts([_spec("a", prompt="v1")])
        assert await store.list_versions("a") == []

    async def test_force_resync_creates_no_version_when_unchanged(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        specs = [_spec("a", prompt="v1")]
        await sync_prompts(specs)
        await sync_prompts(specs, force=True)
        assert await store.list_versions("a") == []

    async def test_sync_prunes_removed_prompts(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_prompts([_spec("a"), _spec("stale")])
        result = await sync_prompts([_spec("a")])
        assert result.pruned == 1
        hashes = await store.get_content_hashes()
        assert "stale" not in hashes

    async def test_force_rewrites_even_when_unchanged(self, store, monkeypatch):
        monkeypatch.setattr(
            "prompts.catalog.get_prompt_catalog_store", lambda: _FakeAsyncCtx(store)
        )
        specs = [_spec("a")]
        await sync_prompts(specs)
        result = await sync_prompts(specs, force=True)
        assert result.upserted == 1
        assert result.skipped == 0

    def test_content_hash_changes_with_prompt_text(self):
        assert prompt_content_hash(_spec("a", prompt="v1")) != prompt_content_hash(
            _spec("a", prompt="v2")
        )


class _FakeAsyncCtx:
    """Wraps an already-open store as an async context manager, so
    `sync_prompts`'s `async with get_prompt_catalog_store() as store` reuses
    the test's in-memory-SQLite-backed store instead of opening a real
    Postgres session."""

    def __init__(self, store):
        self._store = store

    async def __aenter__(self):
        return self._store

    async def __aexit__(self, *exc_info):
        return False
