"""API tests for `/admin/datasets/*` (`api.admin`): import a dataset file
into a new eval suite, export a suite back to a file, and delete a suite —
the admin-facing counterpart to the code-sourced `golden-set` suite
(`evals.catalog.sync_evals`). No live model calls, no real Postgres — same
in-memory-SQLite rule as the rest of the suite."""

import json

import yaml

from evals.catalog import GOLDEN_SET_SUITE_NAME
from storages.postgres.models import EvalCaseRow, EvalSuite
from storages.postgres.store import PostgresEvalCatalogStore

_YAML_DATASET = """
- id: case-1
  task: chat
  question: What does our refund policy say?
  expected_answer: "30 days"
  criteria: [answer_correct]
- id: case-2
  task: chat
  question: What does our warranty policy say?
  expected_answer: "1 year"
  criteria: [answer_correct]
"""

_CSV_DATASET = (
    "id,task,question,expected_answer,criteria\n"
    'case-1,chat,"What does our refund policy say?",30 days,answer_correct\n'
)

_JSON_DATASET = json.dumps(
    [
        {
            "id": "case-1",
            "task": "chat",
            "question": "What does our refund policy say?",
            "expected_answer": "30 days",
            "criteria": ["answer_correct"],
        }
    ]
)


async def _seed_golden_set(session_factory):
    async with session_factory() as session:
        store = PostgresEvalCatalogStore(session)
        suite = EvalSuite(name=GOLDEN_SET_SUITE_NAME, description="golden", content_hash="h1")
        case_rows = [
            EvalCaseRow(
                suite_id="",
                case_id="g1",
                task="chat",
                question="golden question",
                expected_answer="1",
                criteria=["answer_correct"],
            )
        ]
        await store.upsert_suite(suite, case_rows)
        return next(s for s in await store.list_suites() if s.name == GOLDEN_SET_SUITE_NAME)


class TestImportDataset:
    async def test_import_yaml_creates_suite_with_cases(self, client, admin_headers):
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "my-dataset", "description": "test"},
            files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
            headers=admin_headers,
        )
        assert response.status_code == 201
        body = response.json()
        assert body["imported_count"] == 2
        assert body["suite"]["name"] == "my-dataset"

        list_response = await client.get("/admin/evals/suites", headers=admin_headers)
        names = [s["name"] for s in list_response.json()]
        assert "my-dataset" in names

    async def test_import_csv(self, client, admin_headers):
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "csv-dataset"},
            files={"file": ("cases.csv", _CSV_DATASET, "text/csv")},
            headers=admin_headers,
        )
        assert response.status_code == 201
        assert response.json()["imported_count"] == 1

    async def test_import_json(self, client, admin_headers):
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "json-dataset"},
            files={"file": ("cases.json", _JSON_DATASET, "application/json")},
            headers=admin_headers,
        )
        assert response.status_code == 201
        assert response.json()["imported_count"] == 1

    async def test_import_infers_format_from_extension(self, client, admin_headers):
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "inferred"},
            files={"file": ("cases.json", _JSON_DATASET, "application/octet-stream")},
            headers=admin_headers,
        )
        assert response.status_code == 201

    async def test_import_rejects_golden_set_name(self, client, admin_headers):
        response = await client.post(
            "/admin/datasets/import",
            data={"name": GOLDEN_SET_SUITE_NAME},
            files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
            headers=admin_headers,
        )
        assert response.status_code == 400

    async def test_import_rejects_duplicate_name(self, client, admin_headers):
        await client.post(
            "/admin/datasets/import",
            data={"name": "dup"},
            files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
            headers=admin_headers,
        )
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "dup"},
            files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
            headers=admin_headers,
        )
        assert response.status_code == 409

    async def test_import_malformed_file_returns_row_errors(self, client, admin_headers):
        bad_yaml = "- id: case-1\n  task: chat\n  question: no criteria here\n"
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "bad-dataset"},
            files={"file": ("cases.yaml", bad_yaml, "application/yaml")},
            headers=admin_headers,
        )
        assert response.status_code == 422
        assert response.json()["detail"]  # at least one row-level error

    async def test_import_requires_admin(self, client, auth_headers):
        response = await client.post(
            "/admin/datasets/import",
            data={"name": "nope"},
            files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
            headers=auth_headers,
        )
        assert response.status_code == 403


class TestExportDataset:
    async def test_export_yaml_round_trips(self, client, admin_headers):
        imported = (
            await client.post(
                "/admin/datasets/import",
                data={"name": "export-me"},
                files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
                headers=admin_headers,
            )
        ).json()
        suite_id = imported["suite"]["id"]

        response = await client.get(
            f"/admin/datasets/{suite_id}/export?format=yaml", headers=admin_headers
        )
        assert response.status_code == 200
        exported = yaml.safe_load(response.content)
        assert {c["id"] for c in exported} == {"case-1", "case-2"}

    async def test_export_csv(self, client, admin_headers):
        imported = (
            await client.post(
                "/admin/datasets/import",
                data={"name": "export-csv"},
                files={"file": ("cases.csv", _CSV_DATASET, "text/csv")},
                headers=admin_headers,
            )
        ).json()
        suite_id = imported["suite"]["id"]

        response = await client.get(
            f"/admin/datasets/{suite_id}/export?format=csv", headers=admin_headers
        )
        assert response.status_code == 200
        assert "case-1" in response.text

    async def test_export_golden_set_allowed(self, client, admin_headers, db_session_factory):
        suite = await _seed_golden_set(db_session_factory)
        response = await client.get(
            f"/admin/datasets/{suite.id}/export?format=json", headers=admin_headers
        )
        assert response.status_code == 200
        assert json.loads(response.content)[0]["id"] == "g1"

    async def test_export_missing_suite_404s(self, client, admin_headers):
        response = await client.get("/admin/datasets/does-not-exist/export", headers=admin_headers)
        assert response.status_code == 404


class TestDeleteDataset:
    async def test_delete_removes_suite(self, client, admin_headers):
        imported = (
            await client.post(
                "/admin/datasets/import",
                data={"name": "delete-me"},
                files={"file": ("cases.yaml", _YAML_DATASET, "application/yaml")},
                headers=admin_headers,
            )
        ).json()
        suite_id = imported["suite"]["id"]

        response = await client.delete(f"/admin/datasets/{suite_id}", headers=admin_headers)
        assert response.status_code == 204

        list_response = await client.get("/admin/evals/suites", headers=admin_headers)
        assert suite_id not in [s["id"] for s in list_response.json()]

    async def test_delete_golden_set_blocked(self, client, admin_headers, db_session_factory):
        suite = await _seed_golden_set(db_session_factory)
        response = await client.delete(f"/admin/datasets/{suite.id}", headers=admin_headers)
        assert response.status_code == 400

    async def test_delete_missing_suite_404s(self, client, admin_headers):
        response = await client.delete("/admin/datasets/does-not-exist", headers=admin_headers)
        assert response.status_code == 404

    async def test_delete_requires_admin(self, client, auth_headers):
        response = await client.delete("/admin/datasets/whatever", headers=auth_headers)
        assert response.status_code == 403
