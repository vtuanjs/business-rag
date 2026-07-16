"""Fine-tuning: training-file export (positive-only), the simulated job
lifecycle, and gateway registration/pricing of the resulting model."""

import json

import pytest

from ai_gateway import get_finetuned_model, registered_model_ids
from ai_gateway.pricing import estimate_cost_usd
from ai_gateway.registry import clear_registry
from finetune.export import build_training_file
from finetune.jobs import create_finetune_job, result_model_id, run_finetune_job
from storages import (
    FineTuneJobStatus,
    TrainingExample,
    TrainingExampleSource,
    TrainingExampleStatus,
)
from storages.postgres import PostgresFineTuneJobStore, PostgresTrainingExampleStore
from tests.conftest import FakeObjectStore


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_registry()
    yield
    clear_registry()


def _example(dedupe: str, source: TrainingExampleSource, *, prompt="q", completion="a"):
    return TrainingExample(
        dedupe_key=dedupe,
        source=source,
        status=TrainingExampleStatus.APPROVED,
        prompt=prompt,
        completion=completion,
    )


def test_build_training_file_excludes_negatives():
    examples = [
        _example("a", TrainingExampleSource.FEEDBACK_UP, prompt="p1", completion="c1"),
        _example("b", TrainingExampleSource.EVAL_PASS, prompt="p2", completion="c2"),
        _example("c", TrainingExampleSource.FEEDBACK_DOWN, prompt="p3", completion="bad"),
        _example("d", TrainingExampleSource.MANUAL, prompt="", completion="empty-prompt"),
    ]
    payload, included = build_training_file(examples, system_prompt="be helpful")
    lines = [json.loads(line) for line in payload.decode().splitlines()]
    assert len(lines) == 2  # up + eval_pass only
    assert len(included) == 2
    first = lines[0]["messages"]
    assert first[0] == {"role": "system", "content": "be helpful"}
    assert first[1] == {"role": "user", "content": "p1"}
    assert first[2] == {"role": "assistant", "content": "c1"}


def test_build_training_file_empty_when_no_positives():
    payload, included = build_training_file(
        [_example("c", TrainingExampleSource.FEEDBACK_DOWN)], system_prompt=None
    )
    assert payload == b""
    assert included == []


def test_result_model_id_shape():
    mid = result_model_id("openai:gpt-4o", "support", "abcdef1234567890")
    assert mid == "openai:ft-support-abcdef12"
    assert mid.count(":") == 1


async def test_finetune_job_succeeds_and_registers_model(sqlite_session_factory):
    object_store = FakeObjectStore()
    async with sqlite_session_factory() as session:
        job_store = PostgresFineTuneJobStore(session)
        training_store = PostgresTrainingExampleStore(session)
        await training_store.upsert(
            _example("a", TrainingExampleSource.FEEDBACK_UP, prompt="p1", completion="c1")
        )
        await training_store.upsert(
            _example("b", TrainingExampleSource.EVAL_PASS, prompt="p2", completion="c2")
        )

        job = await create_finetune_job(
            job_store,
            training_store,
            base_model="openai:gpt-4o",
            suffix="support",
            created_by=1,
        )
        assert job.status == FineTuneJobStatus.PENDING
        assert job.dataset_size == 2

        done = await run_finetune_job(
            job.id,
            job_store=job_store,
            training_store=training_store,
            object_store=object_store,
        )
        assert done.status == FineTuneJobStatus.SUCCEEDED
        assert done.result_model_id is not None
        assert done.metrics["final_loss"] < done.metrics["loss_curve"][0]
        assert done.training_file_key in object_store._blobs

        # Registered with the gateway → prices like any other model.
        assert done.result_model_id in registered_model_ids()
        spec = get_finetuned_model(done.result_model_id)
        assert spec.base_model == "openai:gpt-4o"
        cost = estimate_cost_usd(done.result_model_id, 1_000_000, 1_000_000)
        assert cost is not None and cost > 0

        # Exported examples are flipped so they aren't silently reused.
        rows, _, _ = await training_store.list_examples(limit=100, offset=0)
        assert all(r.status == TrainingExampleStatus.EXPORTED for r in rows)


async def test_finetune_job_fails_with_no_approved_examples(sqlite_session_factory):
    object_store = FakeObjectStore()
    async with sqlite_session_factory() as session:
        job_store = PostgresFineTuneJobStore(session)
        training_store = PostgresTrainingExampleStore(session)
        job = await create_finetune_job(
            job_store, training_store, base_model="openai:gpt-4o", suffix="x", created_by=1
        )
        done = await run_finetune_job(
            job.id,
            job_store=job_store,
            training_store=training_store,
            object_store=object_store,
        )
        assert done.status == FineTuneJobStatus.FAILED
        assert done.error is not None
