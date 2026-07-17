"""API tests for `/admin/retrieval-datasets/*` and `/admin/retrieval-evals/*`
(`api.admin`, ADR 0018): import a labelled query→relevant-chunk dataset, trigger
a run carrying a retrieval config snapshot (the A/B knob), and read the runs
list/detail. The Celery dispatch is stubbed — no broker, no live retrieval, same
in-memory-SQLite rule as the rest of the suite."""

import json

import pytest

from storages.postgres.models import RetrievalEvalCaseResult
from storages.postgres.store import PostgresRetrievalEvalRunStore

_YAML_DATASET = """
- id: case-1
  query: What does our refund policy say?
  relevant_chunk_ids: [chunk-a, chunk-b]
- id: case-2
  query: What does our warranty cover?
  relevant_chunk_ids: [chunk-c]
"""

_CSV_DATASET = "id,query,relevant_chunk_ids\ncase-1,What is the refund policy?,chunk-a;chunk-b\n"

_JSON_DATASET = json.dumps(
    [{"id": "case-1", "query": "What is the refund policy?", "relevant_chunk_ids": ["chunk-a"]}]
)


@pytest.fixture
def dispatched(monkeypatch):
    """Capture the dispatch instead of hitting a real engine."""
    calls: list[str] = []

    async def _capture(input, **kwargs):
        calls.append(input.run_id)

    monkeypatch.setattr("api.admin.run_retrieval_eval_run_task.aio_run_no_wait", _capture)
    return calls


async def _import(client, admin_headers, *, name="ds", content=_YAML_DATASET, filename="c.yaml"):
    response = await client.post(
        "/admin/retrieval-datasets/import",
        data={"name": name},
        files={"file": (filename, content, "application/yaml")},
        headers=admin_headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["suite"]["id"]


class TestImportDataset:
    async def test_import_yaml_creates_dataset_with_cases(self, client, admin_headers):
        response = await client.post(
            "/admin/retrieval-datasets/import",
            data={"name": "labelled-set", "description": "test"},
            files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
            headers=admin_headers,
        )
        assert response.status_code == 201
        body = response.json()
        assert body["imported_count"] == 2
        assert body["suite"]["name"] == "labelled-set"
        assert body["suite"]["case_count"] == 2

        listed = await client.get("/admin/retrieval-datasets", headers=admin_headers)
        assert [s["name"] for s in listed.json()] == ["labelled-set"]

    @pytest.mark.parametrize(
        "filename,content",
        [("c.csv", _CSV_DATASET), ("c.json", _JSON_DATASET)],
    )
    async def test_import_other_formats_infers_from_extension(
        self, client, admin_headers, filename, content
    ):
        response = await client.post(
            "/admin/retrieval-datasets/import",
            data={"name": f"ds-{filename}"},
            files={"file": (filename, content, "application/octet-stream")},
            headers=admin_headers,
        )
        assert response.status_code == 201
        assert response.json()["imported_count"] == 1

    async def test_duplicate_name_conflicts(self, client, admin_headers):
        await _import(client, admin_headers, name="dupe")
        response = await client.post(
            "/admin/retrieval-datasets/import",
            data={"name": "dupe"},
            files={"file": ("c.yaml", _YAML_DATASET, "application/yaml")},
            headers=admin_headers,
        )
        assert response.status_code == 409

    async def test_malformed_file_reports_every_row_error(self, client, admin_headers):
        # Both entries lack the required `query`.
        bad = json.dumps([{"id": "c1"}, {"id": "c2"}])
        response = await client.post(
            "/admin/retrieval-datasets/import",
            data={"name": "bad"},
            files={"file": ("c.json", bad, "application/json")},
            headers=admin_headers,
        )
        assert response.status_code == 422
        assert len(response.json()["detail"]) == 2


class TestDatasetCasesExportDelete:
    async def test_list_cases(self, client, admin_headers):
        suite_id = await _import(client, admin_headers)
        response = await client.get(
            f"/admin/retrieval-datasets/{suite_id}/cases", headers=admin_headers
        )
        assert response.status_code == 200
        cases = response.json()
        assert [c["case_id"] for c in cases] == ["case-1", "case-2"]
        assert cases[0]["relevant_chunk_ids"] == ["chunk-a", "chunk-b"]

    async def test_export_round_trips(self, client, admin_headers):
        suite_id = await _import(client, admin_headers, name="exportable")
        response = await client.get(
            f"/admin/retrieval-datasets/{suite_id}/export?format=json", headers=admin_headers
        )
        assert response.status_code == 200
        assert "exportable.json" in response.headers["content-disposition"]
        cases = json.loads(response.content)
        assert [c["id"] for c in cases] == ["case-1", "case-2"]
        assert cases[0]["relevant_chunk_ids"] == ["chunk-a", "chunk-b"]

    async def test_delete(self, client, admin_headers):
        suite_id = await _import(client, admin_headers)
        assert (
            await client.delete(f"/admin/retrieval-datasets/{suite_id}", headers=admin_headers)
        ).status_code == 204
        assert (
            await client.get(f"/admin/retrieval-datasets/{suite_id}/cases", headers=admin_headers)
        ).status_code == 404

    async def test_unknown_dataset_404s(self, client, admin_headers):
        assert (
            await client.get("/admin/retrieval-datasets/nope/cases", headers=admin_headers)
        ).status_code == 404
        assert (
            await client.delete("/admin/retrieval-datasets/nope", headers=admin_headers)
        ).status_code == 404


class TestTriggerRun:
    async def test_trigger_snapshots_config_and_dispatches(self, client, admin_headers, dispatched):
        suite_id = await _import(client, admin_headers)
        response = await client.post(
            "/admin/retrieval-evals/runs",
            json={
                "suite_id": suite_id,
                "config": {"query_expansion_enabled": False, "retrieval_dense_limit": 5},
                "k_values": [1, 3],
            },
            headers=admin_headers,
        )
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "RUNNING"
        assert body["suite_name"] == "ds"
        # The snapshot is what makes two runs comparable — only set fields land.
        assert body["config"] == {"query_expansion_enabled": False, "retrieval_dense_limit": 5}
        assert body["k_values"] == [1, 3]
        # One task for the whole run, not one per case.
        assert dispatched == [body["id"]]

    async def test_default_k_values_when_omitted(self, client, admin_headers, dispatched):
        suite_id = await _import(client, admin_headers)
        response = await client.post(
            "/admin/retrieval-evals/runs", json={"suite_id": suite_id}, headers=admin_headers
        )
        assert response.status_code == 202
        assert response.json()["k_values"] == [1, 5, 10]
        assert response.json()["config"] == {}

    async def test_case_ids_subset_is_recorded(self, client, admin_headers, dispatched):
        suite_id = await _import(client, admin_headers)
        response = await client.post(
            "/admin/retrieval-evals/runs",
            json={"suite_id": suite_id, "case_ids": ["case-2"]},
            headers=admin_headers,
        )
        assert response.status_code == 202
        assert response.json()["case_ids"] == ["case-2"]

    async def test_unknown_case_id_rejected(self, client, admin_headers, dispatched):
        suite_id = await _import(client, admin_headers)
        response = await client.post(
            "/admin/retrieval-evals/runs",
            json={"suite_id": suite_id, "case_ids": ["ghost"]},
            headers=admin_headers,
        )
        assert response.status_code == 400
        assert dispatched == []

    async def test_unknown_suite_404s(self, client, admin_headers, dispatched):
        response = await client.post(
            "/admin/retrieval-evals/runs", json={"suite_id": "nope"}, headers=admin_headers
        )
        assert response.status_code == 404

    async def test_invalid_config_value_rejected(self, client, admin_headers, dispatched):
        suite_id = await _import(client, admin_headers)
        response = await client.post(
            "/admin/retrieval-evals/runs",
            json={"suite_id": suite_id, "config": {"retrieval_dense_limit": 0}},
            headers=admin_headers,
        )
        assert response.status_code == 422  # ge=1


class TestRunsListAndDetail:
    async def test_list_and_detail_with_results(
        self, client, admin_headers, dispatched, db_session_factory, sqlite_session_factory
    ):
        suite_id = await _import(client, admin_headers)
        triggered = await client.post(
            "/admin/retrieval-evals/runs", json={"suite_id": suite_id}, headers=admin_headers
        )
        run_id = triggered.json()["id"]

        # Simulate the worker finishing the run.
        async with sqlite_session_factory() as session:
            store = PostgresRetrievalEvalRunStore(session)
            await store.add_result(
                RetrievalEvalCaseResult(
                    run_id=run_id,
                    case_id="case-1",
                    query="What does our refund policy say?",
                    retrieved=["chunk-a"],
                    metrics={"mrr": 1.0, "recall@1": 1.0},
                )
            )

        listed = await client.get("/admin/retrieval-evals/runs", headers=admin_headers)
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["items"][0]["suite_name"] == "ds"

        detail = await client.get(f"/admin/retrieval-evals/runs/{run_id}", headers=admin_headers)
        assert detail.status_code == 200
        results = detail.json()["results"]
        assert [r["case_id"] for r in results] == ["case-1"]
        assert results[0]["retrieved"] == ["chunk-a"]
        assert results[0]["metrics"]["mrr"] == 1.0

    async def test_filter_runs_by_suite(self, client, admin_headers, dispatched):
        a = await _import(client, admin_headers, name="a")
        b = await _import(client, admin_headers, name="b")
        await client.post(
            "/admin/retrieval-evals/runs", json={"suite_id": a}, headers=admin_headers
        )
        await client.post(
            "/admin/retrieval-evals/runs", json={"suite_id": b}, headers=admin_headers
        )

        scoped = await client.get(
            f"/admin/retrieval-evals/runs?suite_id={a}", headers=admin_headers
        )
        assert scoped.json()["total"] == 1
        assert scoped.json()["items"][0]["suite_id"] == a

    async def test_unknown_run_404s(self, client, admin_headers):
        assert (
            await client.get("/admin/retrieval-evals/runs/nope", headers=admin_headers)
        ).status_code == 404
        assert (
            await client.post("/admin/retrieval-evals/runs/nope/reconcile", headers=admin_headers)
        ).status_code == 404


class TestReconcile:
    async def test_reconcile_calls_through_and_returns_refreshed_run(
        self, client, admin_headers, dispatched, monkeypatch
    ):
        # The reconcile itself opens its own session (it outlives the request),
        # so stub it here — its resubmit behavior is covered in
        # tests/test_retrieval_tasks.py against the in-memory store.
        reconciled: list[str] = []

        async def _fake(run_id: str) -> bool:
            reconciled.append(run_id)
            return True

        monkeypatch.setattr("api.admin.reconcile_retrieval_eval_run", _fake)

        suite_id = await _import(client, admin_headers)
        run_id = (
            await client.post(
                "/admin/retrieval-evals/runs", json={"suite_id": suite_id}, headers=admin_headers
            )
        ).json()["id"]

        response = await client.post(
            f"/admin/retrieval-evals/runs/{run_id}/reconcile", headers=admin_headers
        )
        assert response.status_code == 200
        assert response.json()["status"] == "RUNNING"
        assert reconciled == [run_id]
