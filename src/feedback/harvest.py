"""Turn production signal into a curated training corpus.

This is the "feedback loop" half of the feedback→fine-tuning pipeline: it
reads two sources of ground truth and writes deduplicated `TrainingExample`
rows an admin can then review (`/admin/training-data`) and, once approved,
export into a fine-tune file (`finetune.export`).

Sources:

1. **Thumbs feedback** (`ChatMessageFeedback`) — a 👍 on an assistant message
   is a candidate *positive* example; a 👎 is captured as a *negative* (kept
   for error analysis, never exported into a fine-tune file). The message text
   isn't on the feedback row (messages live in LangGraph's checkpointer), so
   the caller injects a `history_provider` that resolves a thread's messages;
   keeping that a parameter is what makes this module testable offline.
2. **Passed eval cases** — a case that passed `answer_correct` is a
   gold (question, expected_answer) pair by construction, so it's harvested
   directly as a positive example with no history lookup needed.

Every write is idempotent on a deterministic `dedupe_key`, so the harvest job
can run daily over an overlapping window without creating duplicates
(`TrainingExampleStore.upsert` also never clobbers a human review decision).
"""

import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import timedelta

from pkg.utils import naive_utcnow
from storages import (
    ChatFeedbackStore,
    EvalCatalogStore,
    EvalRunStore,
    FeedbackRating,
    TrainingExample,
    TrainingExampleSource,
    TrainingExampleStore,
)

logger = logging.getLogger(__name__)

# How far back each harvest run reads feedback. Overlapping windows are safe
# (dedupe_key upsert), so this is a generous catch-up buffer, not a precise
# cursor.
HARVEST_LOOKBACK_DAYS = 7
_FEEDBACK_READ_LIMIT = 1000

# A resolver from a thread id to its chronological messages as (role, text)
# pairs — the same shape `GET /chat/threads/{id}` produces. Injected so the
# harvester needn't know how to read LangGraph's checkpointer.
ThreadHistoryProvider = Callable[[str], Awaitable[Sequence[tuple[str, str]]]]


def feedback_dedupe_key(thread_id: str, message_index: int) -> str:
    return f"feedback:{thread_id}:{message_index}"


def eval_dedupe_key(run_id: str, case_id: str) -> str:
    return f"eval:{run_id}:{case_id}"


def pair_from_history(
    history: Sequence[tuple[str, str]], message_index: int
) -> tuple[str, str] | None:
    """The (prompt, completion) pair a rated message addresses: the assistant
    message at `message_index` is the completion, and the most recent user
    message before it is the prompt. Returns None if the index is out of
    range, doesn't point at an assistant message, or has no preceding user
    turn (nothing to learn from)."""
    if message_index < 0 or message_index >= len(history):
        return None
    role, completion = history[message_index]
    if role != "assistant" or not completion.strip():
        return None
    for prev_role, prev_text in reversed(history[:message_index]):
        if prev_role == "user" and prev_text.strip():
            return (prev_text, completion)
    return None


async def harvest_feedback(
    *,
    feedback_store: ChatFeedbackStore,
    training_store: TrainingExampleStore,
    history_provider: ThreadHistoryProvider,
    lookback_days: int = HARVEST_LOOKBACK_DAYS,
) -> int:
    """Harvest recent thumbs feedback into training examples. Returns the
    number of examples upserted. A thread whose history can't be resolved (or
    a rating that doesn't map to a usable pair) is skipped, not fatal."""
    created_after = naive_utcnow() - timedelta(days=lookback_days)
    rows = await feedback_store.list_recent(created_after=created_after, limit=_FEEDBACK_READ_LIMIT)

    # Cache history per thread so N ratings on one thread cost one lookup.
    history_cache: dict[str, Sequence[tuple[str, str]]] = {}
    harvested = 0
    for row in rows:
        if row.thread_id not in history_cache:
            try:
                history_cache[row.thread_id] = await history_provider(row.thread_id)
            except Exception:
                logger.exception("failed to resolve history for thread %s", row.thread_id)
                history_cache[row.thread_id] = []
        pair = pair_from_history(history_cache[row.thread_id], row.message_index)
        if pair is None:
            continue
        prompt, completion = pair
        source = (
            TrainingExampleSource.FEEDBACK_UP
            if row.rating == FeedbackRating.UP
            else TrainingExampleSource.FEEDBACK_DOWN
        )
        await training_store.upsert(
            TrainingExample(
                dedupe_key=feedback_dedupe_key(row.thread_id, row.message_index),
                source=source,
                prompt=prompt,
                completion=completion,
                rating=row.rating,
                thread_id=row.thread_id,
                message_index=row.message_index,
                meta={"comment": row.comment} if row.comment else {},
            )
        )
        harvested += 1
    return harvested


async def harvest_eval_passes(
    *,
    eval_catalog_store: EvalCatalogStore,
    eval_run_store: EvalRunStore,
    training_store: TrainingExampleStore,
    run_limit: int = 50,
) -> int:
    """Harvest passed eval cases (with a known `expected_answer`) into positive
    training examples. Returns the number upserted. Reads the most recent DONE
    runs; a case that passed is a gold (question, answer) pair by
    construction."""
    runs, _ = await eval_run_store.list_runs(limit=run_limit, offset=0)
    harvested = 0
    cases_by_suite: dict[str, dict[str, object]] = {}
    for run in runs:
        if run.status != "DONE":
            continue
        if run.suite_id not in cases_by_suite:
            cases = await eval_catalog_store.cases_for_suite(run.suite_id)
            cases_by_suite[run.suite_id] = {c.case_id: c for c in cases}
        case_index = cases_by_suite[run.suite_id]
        for result in await eval_run_store.results_for_run(run.id):
            if not result.passed:
                continue
            case = case_index.get(result.case_id)
            if case is None or not case.expected_answer:
                continue
            await training_store.upsert(
                TrainingExample(
                    dedupe_key=eval_dedupe_key(run.id, result.case_id),
                    source=TrainingExampleSource.EVAL_PASS,
                    prompt=case.question,
                    completion=case.expected_answer,
                    rating=FeedbackRating.UP,
                    session_id=result.session_id,
                    meta={"suite_id": run.suite_id, "run_id": run.id, "case_id": result.case_id},
                )
            )
            harvested += 1
    return harvested
