"""API tests for the `/admin` tool-catalog surfaces (`api.admin`): read-only
browsers over the 2-layer tool router's catalogs (`just sync-tools`) and the
few-shot example bank (`just sync-examples`) — no live model calls, no real
Postgres, same rule the rest of the suite follows."""

from storages.postgres.store import (
    PostgresFewShotExampleStore,
    PostgresToolCatalogStore,
    PostgresToolDomainCatalogStore,
)


async def _seed_tool(session_factory, *, name="add", domain_id="math", description=None):
    async with session_factory() as session:
        store = PostgresToolCatalogStore(session)
        await store.upsert(
            name=name,
            domain_id=domain_id,
            description=description or f"a tool named {name}",
            schema_json={},
        )
        await store.replace_exemplars(
            tool_name=name, domain_id=domain_id, exemplars=[("2 + 2", None)]
        )


async def _seed_domain(session_factory, *, domain_id="math"):
    async with session_factory() as session:
        store = PostgresToolDomainCatalogStore(session)
        await store.upsert(domain_id=domain_id, description="arithmetic and algebra")
        await store.replace_exemplars(domain_id=domain_id, exemplars=[("solve for x", None)])


async def _seed_example(session_factory, *, key="add_example"):
    async with session_factory() as session:
        store = PostgresFewShotExampleStore(session)
        await store.upsert(
            key=key,
            question="What is 2 + 2?",
            hint_output={"hints": ["think about addition"]},
            solution_output=None,
            embedding=None,
        )


class TestTools:
    async def test_list_tools_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/tools", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_tools_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_tool(db_session_factory)
        response = await client.get("/admin/tools", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 1
        assert body["items"][0]["name"] == "add"
        assert "exemplars" not in body["items"][0]

    async def test_get_tool_joins_exemplars(self, client, admin_headers, db_session_factory):
        await _seed_tool(db_session_factory)
        response = await client.get("/admin/tools/add", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert body["domain_id"] == "math"
        assert [e["exemplar_text"] for e in body["exemplars"]] == ["2 + 2"]

    async def test_get_missing_tool_404s(self, client, admin_headers):
        response = await client.get("/admin/tools/does-not-exist", headers=admin_headers)
        assert response.status_code == 404

    async def test_list_tools_filters_by_domain(self, client, admin_headers, db_session_factory):
        await _seed_tool(db_session_factory, name="add", domain_id="math")
        await _seed_tool(db_session_factory, name="upper", domain_id="text")
        response = await client.get("/admin/tools?domain_id=text", headers=admin_headers)
        assert response.status_code == 200
        names = [item["name"] for item in response.json()["items"]]
        assert names == ["upper"]

    async def test_list_tools_filters_by_search(self, client, admin_headers, db_session_factory):
        await _seed_tool(db_session_factory, name="add", domain_id="math")
        await _seed_tool(db_session_factory, name="upper", domain_id="text")
        response = await client.get("/admin/tools?search=ADD", headers=admin_headers)
        assert response.status_code == 200
        names = [item["name"] for item in response.json()["items"]]
        assert names == ["add"]

    async def test_list_tools_default_enabled(self, client, admin_headers, db_session_factory):
        await _seed_tool(db_session_factory)
        response = await client.get("/admin/tools", headers=admin_headers)
        assert response.json()["items"][0]["enabled"] is True

    async def test_update_tool_requires_admin(self, client, auth_headers):
        response = await client.patch(
            "/admin/tools/add", json={"enabled": False}, headers=auth_headers
        )
        assert response.status_code == 403

    async def test_update_tool_disables_and_returns_detail(
        self, client, admin_headers, db_session_factory
    ):
        await _seed_tool(db_session_factory)
        response = await client.patch(
            "/admin/tools/add", json={"enabled": False}, headers=admin_headers
        )
        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is False
        assert body["name"] == "add"

        follow_up = await client.get("/admin/tools/add", headers=admin_headers)
        assert follow_up.json()["enabled"] is False

    async def test_update_missing_tool_404s(self, client, admin_headers):
        response = await client.patch(
            "/admin/tools/does-not-exist", json={"enabled": False}, headers=admin_headers
        )
        assert response.status_code == 404


class TestToolDomains:
    async def test_list_tool_domains_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/tool-domains", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_tool_domains_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_domain(db_session_factory)
        response = await client.get("/admin/tool-domains", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body) == 1
        assert body[0]["id"] == "math"

    async def test_get_tool_domain_joins_exemplars(self, client, admin_headers, db_session_factory):
        await _seed_domain(db_session_factory)
        response = await client.get("/admin/tool-domains/math", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert [e["exemplar_text"] for e in body["exemplars"]] == ["solve for x"]

    async def test_get_missing_tool_domain_404s(self, client, admin_headers):
        response = await client.get("/admin/tool-domains/does-not-exist", headers=admin_headers)
        assert response.status_code == 404

    async def test_update_tool_domain_requires_admin(self, client, auth_headers):
        response = await client.patch(
            "/admin/tool-domains/math", json={"enabled": False}, headers=auth_headers
        )
        assert response.status_code == 403

    async def test_update_tool_domain_disables_and_returns_detail(
        self, client, admin_headers, db_session_factory
    ):
        await _seed_domain(db_session_factory)
        response = await client.patch(
            "/admin/tool-domains/math", json={"enabled": False}, headers=admin_headers
        )
        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is False
        assert body["id"] == "math"

        follow_up = await client.get("/admin/tool-domains/math", headers=admin_headers)
        assert follow_up.json()["enabled"] is False

    async def test_update_missing_tool_domain_404s(self, client, admin_headers):
        response = await client.patch(
            "/admin/tool-domains/does-not-exist", json={"enabled": False}, headers=admin_headers
        )
        assert response.status_code == 404


class TestFewShotExamples:
    async def test_list_examples_requires_admin(self, client, auth_headers):
        response = await client.get("/admin/examples", headers=auth_headers)
        assert response.status_code == 403

    async def test_list_examples_returns_rows(self, client, admin_headers, db_session_factory):
        await _seed_example(db_session_factory)
        response = await client.get("/admin/examples", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 1
        assert body["items"][0]["key"] == "add_example"
        assert body["items"][0]["has_hint"] is True
        assert body["items"][0]["has_solution"] is False
        assert "hint_output" not in body["items"][0]

    async def test_get_example_returns_output(self, client, admin_headers, db_session_factory):
        await _seed_example(db_session_factory)
        response = await client.get("/admin/examples/add_example", headers=admin_headers)
        assert response.status_code == 200
        body = response.json()
        assert body["hint_output"] == {"hints": ["think about addition"]}
        assert body["solution_output"] is None

    async def test_get_missing_example_404s(self, client, admin_headers):
        response = await client.get("/admin/examples/does-not-exist", headers=admin_headers)
        assert response.status_code == 404

    async def test_list_examples_filters_by_has_solution(
        self, client, admin_headers, db_session_factory
    ):
        await _seed_example(db_session_factory, key="hint_only")
        async with db_session_factory() as session:
            await PostgresFewShotExampleStore(session).upsert(
                key="solution_only",
                question="What is 3 + 3?",
                hint_output=None,
                solution_output={"overview": "o", "steps": ["s"], "final_answer": "6"},
                embedding=None,
            )
        response = await client.get("/admin/examples?has_solution=true", headers=admin_headers)
        assert response.status_code == 200
        keys = [item["key"] for item in response.json()["items"]]
        assert keys == ["solution_only"]

    async def test_list_examples_filters_by_search(self, client, admin_headers, db_session_factory):
        await _seed_example(db_session_factory, key="add_example")
        async with db_session_factory() as session:
            await PostgresFewShotExampleStore(session).upsert(
                key="other_example",
                question="What is the capital of France?",
                hint_output={"hints": ["think geography"]},
                solution_output=None,
                embedding=None,
            )
        response = await client.get("/admin/examples?search=capital", headers=admin_headers)
        assert response.status_code == 200
        keys = [item["key"] for item in response.json()["items"]]
        assert keys == ["other_example"]
