"""Tests for the Layer-1 domain catalog: PostgresToolDomainCatalogStore's
`enabled_domain_ids` candidate lookup — a plain `SELECT` filtered by the
admin kill-switch, no embedding involved (domain ranking was removed; the
taxonomy is too small for retrieval to narrow anything) — plus
upsert/replace_exemplars/prune. In-memory SQLite, no real Postgres, no
network, same rule the rest of the storage-layer tests follow."""

import pytest
from sqlmodel import select

from storages.postgres import AiToolDomain, AiToolDomainExemplar, PostgresToolDomainCatalogStore


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresToolDomainCatalogStore(session)


async def _seed(store):
    # Two domains whose closest exemplar is near [1,0,0], one near [0,1,0].
    await store.upsert(domain_id="math", description="math")
    await store.replace_exemplars(domain_id="math", exemplars=[("m", [1.0, 0.0, 0.0])])
    await store.upsert(domain_id="physics", description="physics")
    await store.replace_exemplars(domain_id="physics", exemplars=[("p", [0.9, 0.1, 0.0])])
    await store.upsert(domain_id="text", description="text")
    await store.replace_exemplars(domain_id="text", exemplars=[("t", [0.0, 1.0, 0.0])])


class TestEnabledDomainIds:
    async def test_returns_every_allowed_domain(self, store):
        await _seed(store)
        # No narrowing: the whole allowed set comes back, which is exactly why
        # ranking them by embedding was removed.
        assert await store.enabled_domain_ids(["math", "physics", "text"]) == [
            "math",
            "physics",
            "text",
        ]

    async def test_filters_to_allowed_domains_only(self, store):
        # A domain in the catalog but absent from the in-code taxonomy (a
        # stale row awaiting the next sync's prune) is never a candidate.
        await _seed(store)
        assert await store.enabled_domain_ids(["math", "physics"]) == ["math", "physics"]

    async def test_ignores_unknown_domain_ids(self, store):
        await _seed(store)
        assert await store.enabled_domain_ids(["math", "not_catalogued"]) == ["math"]

    async def test_empty_allowed_domains_returns_empty(self, store):
        await _seed(store)
        assert await store.enabled_domain_ids([]) == []

    async def test_unsynced_catalog_returns_empty(self, store):
        # Nothing seeded — the router degrades to search_documents-only.
        assert await store.enabled_domain_ids(["math"]) == []

    async def test_excludes_disabled_domains(self, store):
        await _seed(store)
        await store.set_enabled("math", False)
        assert await store.enabled_domain_ids(["math", "physics", "text"]) == ["physics", "text"]

    async def test_re_enabling_restores_candidacy(self, store):
        await _seed(store)
        await store.set_enabled("math", False)
        await store.set_enabled("math", True)
        assert "math" in await store.enabled_domain_ids(["math", "physics", "text"])


class TestSetEnabled:
    async def test_updates_and_returns_row(self, store):
        await store.upsert(domain_id="math", description="math")
        row = await store.set_enabled("math", False)
        assert row is not None
        assert row.enabled is False
        assert (await store.get_domain("math")).enabled is False

    async def test_unknown_domain_returns_none(self, store):
        assert await store.set_enabled("does-not-exist", False) is None


class TestUpsert:
    async def test_updates_existing_row_in_place(self, store, sqlite_session_factory):
        await store.upsert(domain_id="math", description="old")
        await store.upsert(domain_id="math", description="new")
        async with sqlite_session_factory() as session:
            rows = (await session.exec(select(AiToolDomain).where(AiToolDomain.id == "math"))).all()
        assert len(rows) == 1
        assert rows[0].description == "new"


class TestReplaceExemplars:
    async def test_overwrites_prior_exemplars(self, store, sqlite_session_factory):
        await store.upsert(domain_id="math", description="math")
        await store.replace_exemplars(
            domain_id="math", exemplars=[("a", [1.0, 0.0]), ("b", [0.0, 1.0])]
        )
        embedded = await store.replace_exemplars(domain_id="math", exemplars=[("c", [1.0, 0.0])])
        assert embedded == 1
        async with sqlite_session_factory() as session:
            rows = (
                await session.exec(
                    select(AiToolDomainExemplar).where(AiToolDomainExemplar.domain_id == "math")
                )
            ).all()
        assert {r.exemplar_text for r in rows} == {"c"}


class TestCatalogHash:
    async def test_defaults_empty_then_roundtrips(self, store):
        await store.upsert(domain_id="math", description="math")
        assert await store.get_catalog_hashes() == {"math": ""}
        await store.set_catalog_hash("math", "abc123")
        assert await store.get_catalog_hashes() == {"math": "abc123"}

    async def test_set_is_noop_for_absent_domain(self, store):
        await store.set_catalog_hash("ghost", "deadbeef")  # no row → no-op, no error
        assert await store.get_catalog_hashes() == {}


class TestPrune:
    async def test_deletes_rows_not_in_keep(self, store, sqlite_session_factory):
        await _seed(store)
        deleted = await store.prune(["math"])
        assert deleted == 2
        async with sqlite_session_factory() as session:
            remaining = {r.id for r in (await session.exec(select(AiToolDomain))).all()}
            # Pruned domains' exemplars are cleaned up too, so retrieval can't
            # surface a domain that no longer exists.
            exemplar_domains = {
                r.domain_id for r in (await session.exec(select(AiToolDomainExemplar))).all()
            }
        assert remaining == {"math"}
        assert exemplar_domains == {"math"}

    async def test_noop_when_all_kept(self, store):
        await _seed(store)
        assert await store.prune(["math", "physics", "text"]) == 0
