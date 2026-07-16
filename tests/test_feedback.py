"""Feedback harvesting: pairing history to a rated message, and both harvest
sources writing deduplicated training examples. In-memory SQLite, no network."""

from feedback.harvest import (
    eval_dedupe_key,
    feedback_dedupe_key,
    harvest_eval_passes,
    harvest_feedback,
    pair_from_history,
)
from storages import (
    EvalCaseResult,
    EvalCaseRow,
    EvalRun,
    EvalSuite,
    FeedbackRating,
    TrainingExampleSource,
    TrainingExampleStatus,
)
from storages.postgres import (
    PostgresChatFeedbackStore,
    PostgresEvalCatalogStore,
    PostgresEvalRunStore,
    PostgresTrainingExampleStore,
)

_HISTORY = [
    ("user", "what is our refund policy?"),
    ("assistant", "Refunds are issued within 30 days. [1]"),
    ("user", "and for digital goods?"),
    ("assistant", "Digital goods are non-refundable. [1]"),
]


def test_pair_from_history_finds_preceding_user_turn():
    assert pair_from_history(_HISTORY, 1) == (
        "what is our refund policy?",
        "Refunds are issued within 30 days. [1]",
    )
    assert pair_from_history(_HISTORY, 3) == (
        "and for digital goods?",
        "Digital goods are non-refundable. [1]",
    )


def test_pair_from_history_rejects_non_assistant_and_out_of_range():
    assert pair_from_history(_HISTORY, 0) is None  # a user message
    assert pair_from_history(_HISTORY, 99) is None
    assert pair_from_history([("assistant", "hi")], 0) is None  # no preceding user


async def test_harvest_feedback_snapshots_and_dedupes(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        feedback_store = PostgresChatFeedbackStore(session)
        training_store = PostgresTrainingExampleStore(session)
        await feedback_store.upsert_feedback(
            thread_id="t1", message_index=1, rating=FeedbackRating.UP, comment="great", created_by=1
        )
        await feedback_store.upsert_feedback(
            thread_id="t1", message_index=3, rating=FeedbackRating.DOWN, comment=None, created_by=1
        )

        async def history_provider(thread_id: str):
            return _HISTORY if thread_id == "t1" else []

        n = await harvest_feedback(
            feedback_store=feedback_store,
            training_store=training_store,
            history_provider=history_provider,
        )
        assert n == 2

        up = await training_store.get(
            (await _find_by_dedupe(training_store, feedback_dedupe_key("t1", 1)))
        )
        assert up.source == TrainingExampleSource.FEEDBACK_UP
        assert up.completion == "Refunds are issued within 30 days. [1]"
        assert up.meta == {"comment": "great"}

        down_id = await _find_by_dedupe(training_store, feedback_dedupe_key("t1", 3))
        down = await training_store.get(down_id)
        assert down.source == TrainingExampleSource.FEEDBACK_DOWN

        # Re-harvest is idempotent — no duplicates.
        again = await harvest_feedback(
            feedback_store=feedback_store,
            training_store=training_store,
            history_provider=history_provider,
        )
        assert again == 2
        _, _, total = await training_store.list_examples(limit=100, offset=0)
        assert total == 2


async def test_harvest_eval_passes(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        catalog = PostgresEvalCatalogStore(session)
        runs = PostgresEvalRunStore(session)
        training_store = PostgresTrainingExampleStore(session)

        suite = EvalSuite(id="suite-1", name="golden-set")
        case = EvalCaseRow(
            suite_id="suite-1",
            case_id="c1",
            task="chat",
            question="what is the capital of France?",
            expected_answer="Paris.",
            criteria=["answer_correct"],
        )
        await catalog.create_suite(suite, [case])
        run = await runs.create_run(
            EvalRun(id="run-1", suite_id="suite-1", status="DONE", total_count=1, passed_count=1)
        )
        await runs.add_result(
            EvalCaseResult(run_id=run.id, case_id="c1", passed=True, session_id="sess-x")
        )

        n = await harvest_eval_passes(
            eval_catalog_store=catalog,
            eval_run_store=runs,
            training_store=training_store,
        )
        assert n == 1
        example_id = await _find_by_dedupe(training_store, eval_dedupe_key("run-1", "c1"))
        example = await training_store.get(example_id)
        assert example.source == TrainingExampleSource.EVAL_PASS
        assert example.prompt == "what is the capital of France?"
        assert example.completion == "Paris."
        assert example.status == TrainingExampleStatus.PENDING


async def _find_by_dedupe(training_store, dedupe_key: str) -> str:
    rows, _, _ = await training_store.list_examples(limit=100, offset=0)
    return next(r.id for r in rows if r.dedupe_key == dedupe_key)
