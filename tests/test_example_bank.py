"""Tests for the few-shot example bank: `examples.loader`'s read of
`data/few_shot_examples/<domain>/<grade>/*.yaml`, PostgresFewShotExampleStore's
per-output-column retrieval/upsert/prune, plus the `sync_examples` job that
populates it from the YAML-file bank. In-memory SQLite, stubbed embeddings —
no real Postgres, no network, same rule the rest of the storage-layer tests
follow (so retrieval exercises the Python brute-force path, not pgvector)."""

import pytest

from examples.bank import EXAMPLES, EXAMPLES_BY_DOMAIN, ExampleSpec
from examples.catalog import example_content_hash, sync_examples
from examples.loader import ANY_GRADE_DIR, EXAMPLES_DIR, all_examples, load_examples
from modules.hint import HintOutput
from modules.solution import SolutionOutput
from storages.interface import ExampleOutputField
from storages.postgres import PostgresFewShotExampleStore
from tool_names import ToolDomain


class TestLoader:
    def test_all_examples_match_their_files(self):
        specs = all_examples()
        files = {p.stem for p in EXAMPLES_DIR.glob("*/*/*.yaml")}
        assert files == {spec.key for spec in specs}

    def test_load_examples_matches_domain_directory(self):
        for domain in EXAMPLES_BY_DOMAIN:
            files = {p.stem for p in (EXAMPLES_DIR / domain.value).glob("*/*.yaml")}
            assert files == {spec.key for spec in load_examples(domain.value)}

    def test_load_examples_returns_empty_for_unknown_domain(self):
        assert load_examples("not-a-real-domain") == []

    def test_bank_matches_all_examples(self):
        assert {e.key for e in EXAMPLES} == {e.key for e in all_examples()}

    def test_load_examples_stamps_domain_from_directory(self):
        math_examples = load_examples(ToolDomain.MATH.value)
        assert math_examples  # sanity: the math bank isn't empty
        assert all(e.domain == ToolDomain.MATH for e in math_examples)

    def test_load_examples_stamps_grade_from_subdirectory(self, tmp_path, monkeypatch):
        monkeypatch.setattr("examples.loader.EXAMPLES_DIR", tmp_path)
        (tmp_path / "math" / ANY_GRADE_DIR).mkdir(parents=True)
        (tmp_path / "math" / "9").mkdir(parents=True)
        (tmp_path / "math" / ANY_GRADE_DIR / "generic.yaml").write_text(
            "key: generic\nquestion: q\n"
        )
        (tmp_path / "math" / "9" / "grade9.yaml").write_text("key: grade9\nquestion: q\n")

        specs = {spec.key: spec for spec in load_examples(ToolDomain.MATH.value)}

        assert specs["generic"].grade is None
        assert specs["grade9"].grade == "9"


@pytest.fixture
async def store(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        yield PostgresFewShotExampleStore(session)


async def _seed(store):
    await store.upsert(
        key="hint_only",
        question="hint only question",
        hint_output={"hints": ["a hint"]},
        solution_output=None,
        embedding=[1.0, 0.0, 0.0],
    )
    await store.upsert(
        key="solution_only",
        question="solution only question",
        hint_output=None,
        solution_output={"overview": "o", "steps": ["s"], "final_answer": "42"},
        embedding=[0.0, 1.0, 0.0],
    )
    await store.upsert(
        key="both",
        question="both question",
        hint_output={"hints": ["another hint"]},
        solution_output={"overview": "o2", "steps": ["s2"], "final_answer": "7"},
        embedding=[0.9, 0.1, 0.0],
    )


class TestRetrieve:
    async def test_ranks_by_similarity(self, store):
        await _seed(store)
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT, embedding=[1.0, 0.0, 0.0], limit=5
        )
        assert [r["question"] for r in rows] == ["hint only question", "both question"]

    async def test_respects_limit(self, store):
        await _seed(store)
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT, embedding=[1.0, 0.0, 0.0], limit=1
        )
        assert len(rows) == 1
        assert rows[0]["question"] == "hint only question"

    async def test_column_scoped_a_hint_only_row_is_invisible_to_solution_retrieve(self, store):
        await _seed(store)
        rows = await store.retrieve(
            output_field=ExampleOutputField.SOLUTION, embedding=[1.0, 0.0, 0.0], limit=5
        )
        questions = [r["question"] for r in rows]
        assert "hint only question" not in questions
        assert "solution only question" in questions

    async def test_none_embedding_returns_empty(self, store):
        await _seed(store)
        assert (
            await store.retrieve(output_field=ExampleOutputField.HINT, embedding=None, limit=5)
            == []
        )

    async def test_skips_rows_without_embedding(self, store):
        await store.upsert(
            key="noemb",
            question="no embedding",
            hint_output={"hints": ["x"]},
            solution_output=None,
            embedding=None,
        )
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT, embedding=[1.0, 0.0, 0.0], limit=5
        )
        assert rows == []

    async def test_output_payload_is_returned_verbatim(self, store):
        await _seed(store)
        rows = await store.retrieve(
            output_field=ExampleOutputField.SOLUTION, embedding=[0.0, 1.0, 0.0], limit=1
        )
        assert rows[0]["output"] == {"overview": "o", "steps": ["s"], "final_answer": "42"}

    async def test_domain_id_filter_excludes_other_domains(self, store):
        await store.upsert(
            key="math_q",
            question="math question",
            hint_output={"hints": ["m"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            domain_id=ToolDomain.MATH.value,
        )
        await store.upsert(
            key="physics_q",
            question="physics question, embeds identically",
            hint_output={"hints": ["p"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            domain_id=ToolDomain.PHYSICS.value,
        )
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            domain_id=ToolDomain.MATH.value,
        )
        assert [r["question"] for r in rows] == ["math question"]

    async def test_no_domain_id_filter_returns_every_domain(self, store):
        await store.upsert(
            key="math_q",
            question="math question",
            hint_output={"hints": ["m"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            domain_id=ToolDomain.MATH.value,
        )
        await store.upsert(
            key="physics_q",
            question="physics question",
            hint_output={"hints": ["p"]},
            solution_output=None,
            embedding=[0.9, 0.1, 0.0],
            domain_id=ToolDomain.PHYSICS.value,
        )
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT, embedding=[1.0, 0.0, 0.0], limit=5
        )
        assert {r["question"] for r in rows} == {"math question", "physics question"}

    async def test_school_filter_is_exact_or_null(self, store):
        await store.upsert(
            key="middle",
            question="middle school question",
            hint_output={"hints": ["m"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            school="middle-school",
        )
        await store.upsert(
            key="high",
            question="high school question",
            hint_output={"hints": ["h"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            school="high-school",
        )
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            school="high-school",
        )
        assert [r["question"] for r in rows] == ["high school question"]

    async def test_grade_in_filter_restricts_to_listed_grades(self, store):
        # The store itself only does plain list membership — expanding one
        # requested grade into "every grade at or below it" is
        # ExampleRetriever's job (see test_example_retriever.py), not this
        # layer's.
        await store.upsert(
            key="grade5",
            question="grade 5 question",
            hint_output={"hints": ["g5"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade="5",
        )
        await store.upsert(
            key="grade8",
            question="grade 8 question",
            hint_output={"hints": ["g8"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade="8",
        )
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            grade_in=["5"],
        )
        assert [r["question"] for r in rows] == ["grade 5 question"]

        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            grade_in=["5", "8"],
        )
        assert {r["question"] for r in rows} == {"grade 5 question", "grade 8 question"}

        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            grade_in=["3"],
        )
        assert rows == []

    async def test_grade_in_prioritizes_the_requested_grade_over_lower_or_generic(self, store):
        # All three rows embed identically (same question) so similarity
        # can't be the tiebreaker — grade proximity to the request must be
        # what orders them: requested grade first, then progressively
        # lower grades, generic (NULL) last.
        await store.upsert(
            key="generic",
            question="q",
            hint_output={"hints": ["generic"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade=None,
        )
        await store.upsert(
            key="grade5",
            question="q",
            hint_output={"hints": ["g5"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade="5",
        )
        await store.upsert(
            key="grade8",
            question="q",
            hint_output={"hints": ["g8"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade="8",
        )
        await store.upsert(
            key="grade10",
            question="q",
            hint_output={"hints": ["g10"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade="10",
        )

        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=4,
            grade_in=["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
        )
        assert [r["output"]["hints"][0] for r in rows] == ["g10", "g8", "g5", "generic"]

    async def test_null_grade_and_school_are_generic_and_match_any_filter_value(self, store):
        await store.upsert(
            key="generic",
            question="applies to every grade",
            hint_output={"hints": ["generic"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade=None,
            school=None,
        )
        await store.upsert(
            key="grade5_only",
            question="grade 5 only",
            hint_output={"hints": ["g5"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
            grade="5",
            school="middle-school",
        )
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            grade_in=["3"],
        )
        # grade5_only's grade ("5") isn't in the requested list — only the
        # generic (NULL grade) row matches.
        assert [r["question"] for r in rows] == ["applies to every grade"]

        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT,
            embedding=[1.0, 0.0, 0.0],
            limit=5,
            grade_in=["5"],
        )
        assert {r["question"] for r in rows} == {"applies to every grade", "grade 5 only"}


class TestUpsertAndPrune:
    async def test_upsert_is_keyed_on_key(self, store):
        await store.upsert(
            key="k1",
            question="v1",
            hint_output={"hints": ["a"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
        )
        await store.upsert(
            key="k1",
            question="v2",
            hint_output={"hints": ["b"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
        )
        hashes = await store.get_content_hashes()
        assert list(hashes) == ["k1"]
        rows = await store.retrieve(
            output_field=ExampleOutputField.HINT, embedding=[1.0, 0.0, 0.0], limit=5
        )
        assert rows == [{"question": "v2", "output": {"hints": ["b"]}}]

    async def test_prune_deletes_keys_not_kept(self, store):
        await _seed(store)
        deleted = await store.prune(["both"])
        assert deleted == 2
        hashes = await store.get_content_hashes()
        assert list(hashes) == ["both"]


class TestSyncExamples:
    async def _embed(self, text: str):
        return [float(len(text)), 0.0, 0.0]

    async def test_sync_upserts_every_example(self, store, monkeypatch):
        monkeypatch.setattr(
            "examples.catalog.get_few_shot_example_store", lambda: _FakeAsyncCtx(store)
        )
        result = await sync_examples(embed=self._embed)
        assert result.upserted == len(EXAMPLES)
        assert result.pruned == 0
        hashes = await store.get_content_hashes()
        assert set(hashes) == {e.key for e in EXAMPLES}

    async def test_sync_stamps_domain_id_from_each_examples_domain(self, store, monkeypatch):
        monkeypatch.setattr(
            "examples.catalog.get_few_shot_example_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_examples(embed=self._embed)
        a_math_example = next(e for e in EXAMPLES if e.domain == ToolDomain.MATH)
        row = await store.get_example(a_math_example.key)
        assert row.domain_id == ToolDomain.MATH.value

    async def test_sync_skips_unchanged_examples(self, store, monkeypatch):
        monkeypatch.setattr(
            "examples.catalog.get_few_shot_example_store", lambda: _FakeAsyncCtx(store)
        )
        await sync_examples(embed=self._embed)
        result = await sync_examples(embed=self._embed)
        assert result.upserted == 0
        assert result.skipped == len(EXAMPLES)

    async def test_sync_prunes_removed_examples(self, store, monkeypatch):
        monkeypatch.setattr(
            "examples.catalog.get_few_shot_example_store", lambda: _FakeAsyncCtx(store)
        )
        await store.upsert(
            key="stale",
            question="stale question",
            hint_output={"hints": ["x"]},
            solution_output=None,
            embedding=[1.0, 0.0, 0.0],
        )
        result = await sync_examples(embed=self._embed)
        assert result.pruned == 1
        hashes = await store.get_content_hashes()
        assert "stale" not in hashes


class _FakeAsyncCtx:
    """Wraps an already-open store as an async context manager, so
    `sync_examples`'s `async with get_few_shot_example_store() as store`
    reuses the test's in-memory-SQLite-backed store instead of opening a
    real Postgres session."""

    def __init__(self, store):
        self._store = store

    async def __aenter__(self):
        return self._store

    async def __aexit__(self, *exc):
        return False


def test_content_hash_changes_when_output_changes():
    base = ExampleSpec(key="k", question="q", hint_output=HintOutput(hints=["a"]))
    changed = ExampleSpec(key="k", question="q", hint_output=HintOutput(hints=["b"]))
    assert example_content_hash(base) != example_content_hash(changed)


def test_content_hash_is_stable_for_identical_content():
    a = ExampleSpec(
        key="k",
        question="q",
        solution_output=SolutionOutput(overview="o", steps=["s"], final_answer="1"),
    )
    b = ExampleSpec(
        key="k",
        question="q",
        solution_output=SolutionOutput(overview="o", steps=["s"], final_answer="1"),
    )
    assert example_content_hash(a) == example_content_hash(b)
