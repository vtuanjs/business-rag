"""Experiments: deterministic assignment, override application, the canary
guard, the store, and the /admin surface. No network, no real Postgres — the
in-memory SQLite engine from conftest, same as every other storage test."""

import pytest

from agents.context import RagContext
from experiments.assignment import assign, bucket_fraction
from experiments.canary import _candidate_and_baseline, evaluate_guard
from experiments.models import CanaryGuard, Variant, VariantOverrides
from experiments.service import (
    EXPERIMENT_SCORE_NAME,
    apply_overrides,
    assign_running_experiments,
    experiment_results,
    experiment_score_value,
)
from storages import (
    Experiment,
    ExperimentKind,
    ExperimentStatus,
    ScoreType,
    TraceScore,
    LlmUsage,
)
from storages.postgres import PostgresExperimentStore, PostgresTraceStore

_VARIANTS = [
    Variant(key="control", weight=1.0),
    Variant(key="treatment", weight=1.0),
]


def test_bucket_fraction_is_in_unit_interval_and_deterministic():
    frac = bucket_fraction("exp:user:1")
    assert 0.0 <= frac < 1.0
    assert bucket_fraction("exp:user:1") == frac


def test_assign_is_deterministic_and_salted_by_experiment():
    a = assign("exp-a", "user:5", _VARIANTS)
    assert a == assign("exp-a", "user:5", _VARIANTS)  # sticky
    # Same unit, different experiment → independently bucketed (no correlation).
    salts = {assign(f"exp-{i}", "user:5", _VARIANTS) for i in range(20)}
    assert salts == {"control", "treatment"}


def test_assign_respects_weights():
    variants = [Variant(key="a", weight=9.0), Variant(key="b", weight=1.0)]
    counts = {"a": 0, "b": 0}
    for i in range(2000):
        counts[assign("exp", f"user:{i}", variants)] += 1
    # ~90/10 split; generous bounds so this never flakes.
    assert counts["a"] > counts["b"] * 4


def test_apply_overrides_layers_only_set_fields():
    base = RagContext(chat_model_chain=["openai:gpt"], chat_temperature=0.3)
    variant = Variant(
        key="t",
        weight=1.0,
        overrides=VariantOverrides(chat_temperature=0.9, chat_system_prompt="be terse"),
    )
    result = apply_overrides(base, [variant])
    assert result.chat_temperature == 0.9
    assert result.chat_system_prompt == "be terse"
    assert result.chat_model_chain == ["openai:gpt"]  # untouched


def test_apply_overrides_noop_returns_base():
    base = RagContext(chat_temperature=0.3)
    assert apply_overrides(base, []) is base


def test_evaluate_guard_flags_each_breach():
    guard = CanaryGuard(
        max_error_rate=0.1,
        max_p95_latency_ms=1000,
        max_cost_usd_per_session=0.01,
        min_retrieval_confidence=0.5,
    )
    breaches = evaluate_guard(
        guard,
        latency={"error_rate": 0.2, "p95_duration_ms": 2000.0},
        scores={"retrieval_confidence": {"mean": 0.3, "count": 5}},
        avg_cost_usd=0.05,
    )
    assert len(breaches) == 4


def test_evaluate_guard_clean_when_within_ceilings():
    guard = CanaryGuard(max_error_rate=0.1, min_retrieval_confidence=0.5)
    breaches = evaluate_guard(
        guard,
        latency={"error_rate": 0.0, "p95_duration_ms": 100.0},
        scores={"retrieval_confidence": {"mean": 0.9, "count": 5}},
        avg_cost_usd=0.001,
    )
    assert breaches == []


def test_candidate_is_smallest_weight_without_explicit_baseline():
    variants = [Variant(key="stable", weight=9.0), Variant(key="new", weight=1.0)]
    candidate, baseline = _candidate_and_baseline(variants, CanaryGuard())
    assert candidate.key == "new"
    assert baseline.key == "stable"


async def test_store_roundtrip_and_sticky_assignment(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresExperimentStore(session)
        exp = await store.create(
            Experiment(
                name="tone-test",
                kind=ExperimentKind.AB_TEST,
                status=ExperimentStatus.RUNNING,
                variants=[v.model_dump() for v in _VARIANTS],
            )
        )
        assert [e.id for e in await store.list_running()] == [exp.id]

        a1 = await store.record_assignment(
            experiment_id=exp.id, unit_id="user:1", variant_key="control", session_id=None
        )
        a2 = await store.record_assignment(
            experiment_id=exp.id, unit_id="user:1", variant_key="control", session_id="sess-1"
        )
        assert a1.id == a2.id  # idempotent, sticky
        assert a2.session_id == "sess-1"  # backfilled

        await store.record_assignment(
            experiment_id=exp.id, unit_id="user:2", variant_key="treatment", session_id=None
        )
        assert await store.assignment_counts(exp.id) == {"control": 1, "treatment": 1}

        rolled = await store.set_status(exp.id, ExperimentStatus.ROLLED_BACK, decided=True)
        assert rolled.status == ExperimentStatus.ROLLED_BACK
        assert rolled.decided_at is not None
        assert await store.list_running() == []


async def test_assign_running_experiments_persists_and_returns(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        store = PostgresExperimentStore(session)
        exp = await store.create(
            Experiment(
                name="e1",
                kind=ExperimentKind.AB_TEST,
                status=ExperimentStatus.RUNNING,
                variants=[v.model_dump() for v in _VARIANTS],
            )
        )
        applied = await assign_running_experiments(store, user_id=7, thread_id="t1")
        assert len(applied) == 1
        variant, info = applied[0]
        assert info.experiment_id == exp.id
        assert variant.key == info.variant_key
        assert await store.assignment_counts(exp.id) == {info.variant_key: 1}


async def test_experiment_results_aggregates_tagged_sessions(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        exp_store = PostgresExperimentStore(session)
        trace_store = PostgresTraceStore(session)
        exp = await exp_store.create(
            Experiment(
                name="quality-test",
                kind=ExperimentKind.AB_TEST,
                status=ExperimentStatus.RUNNING,
                variants=[v.model_dump() for v in _VARIANTS],
            )
        )
        await exp_store.record_assignment(
            experiment_id=exp.id, unit_id="user:1", variant_key="treatment", session_id="s1"
        )
        # Tag session s1 as treatment + give it a numeric quality score + a cost span.
        await trace_store.add_scores(
            [
                TraceScore(
                    session_id="s1",
                    name=EXPERIMENT_SCORE_NAME,
                    data_type=ScoreType.CATEGORICAL,
                    value_str=experiment_score_value(exp.id, "treatment"),
                ),
                TraceScore(
                    session_id="s1",
                    name="retrieval_confidence",
                    data_type=ScoreType.NUMERIC,
                    value_num=0.8,
                ),
            ]
        )
        await trace_store.add_usage(
            [
                LlmUsage(
                    id="usage-1",
                    session_id="s1",
                    model_id="openai:gpt-4o",
                    provider="openai",
                    outcome="success",
                    cost_usd=0.02,
                )
            ]
        )

        results = await experiment_results(exp_store, trace_store, exp)
        by_key = {v.variant_key: v for v in results.variants}
        assert by_key["treatment"].session_count == 1
        assert by_key["treatment"].exposure == 1
        assert by_key["treatment"].scores["retrieval_confidence"]["mean"] == pytest.approx(0.8)
        assert by_key["treatment"].total_cost_usd == pytest.approx(0.02)
        assert by_key["control"].session_count == 0


async def test_admin_experiment_lifecycle(client, admin_headers):
    body = {
        "name": "prompt-ab",
        "kind": "AB_TEST",
        "variants": [
            {"key": "control", "weight": 1.0, "overrides": {}},
            {"key": "terse", "weight": 1.0, "overrides": {"chat_temperature": 0.1}},
        ],
    }
    created = await client.post("/admin/experiments", json=body, headers=admin_headers)
    assert created.status_code == 201
    exp_id = created.json()["id"]

    # Duplicate name → 409.
    dup = await client.post("/admin/experiments", json=body, headers=admin_headers)
    assert dup.status_code == 409

    listed = await client.get("/admin/experiments", headers=admin_headers)
    assert listed.json()["total"] == 1

    started = await client.patch(
        f"/admin/experiments/{exp_id}/status", json={"status": "RUNNING"}, headers=admin_headers
    )
    assert started.json()["status"] == "RUNNING"

    results = await client.get(f"/admin/experiments/{exp_id}/results", headers=admin_headers)
    assert results.status_code == 200
    assert {v["variant_key"] for v in results.json()["variants"]} == {"control", "terse"}

    missing = await client.get("/admin/experiments/nope/results", headers=admin_headers)
    assert missing.status_code == 404


async def test_admin_experiment_requires_admin(client, auth_headers):
    resp = await client.get("/admin/experiments", headers=auth_headers)
    assert resp.status_code == 403
