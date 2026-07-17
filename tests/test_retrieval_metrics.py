"""`evals.retrieval_metrics` (pure IR metrics) and `evals.retrieval`'s harness
aggregation, exercised with a fake retriever — no models, no corpus."""

import math

import pytest

from evals.retrieval import RetrievalEvalCase, run_retrieval_evals
from evals.retrieval_metrics import (
    evaluate_one,
    hit_rate_at_k,
    mean_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "d", "z"}
    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(1 / 3)  # only "a" in top-2
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)  # "a","d"
    assert recall_at_k(retrieved, set(), 4) == 0.0  # no labels


def test_precision_at_k():
    retrieved = ["a", "b", "c"]
    relevant = {"a", "c"}
    assert precision_at_k(retrieved, relevant, 2) == pytest.approx(0.5)  # 1 of top-2
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, relevant, 0) == 0.0


def test_hit_rate_at_k():
    assert hit_rate_at_k(["a", "b"], {"b"}, 2) == 1.0
    assert hit_rate_at_k(["a", "b"], {"b"}, 1) == 0.0  # "b" is at rank 2
    assert hit_rate_at_k(["a"], set(), 1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == pytest.approx(0.5)  # first hit at rank 2
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0  # no hit


def test_ndcg_at_k_rewards_earlier_hits():
    # Same relevant set, better ordering scores higher.
    good = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
    worse = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
    assert good == 1.0  # single relevant at rank 1 == ideal
    assert worse == pytest.approx(1.0 / math.log2(4))
    assert good > worse


def test_evaluate_one_keys_and_values():
    metrics = evaluate_one(["a", "b", "c"], {"a", "c"}, k_values=(1, 3))
    assert set(metrics) == {
        "mrr",
        "recall@1",
        "precision@1",
        "hit@1",
        "recall@3",
        "precision@3",
        "hit@3",
        "ndcg@3",
    }
    assert metrics["hit@1"] == 1.0
    assert metrics["recall@3"] == 1.0


def test_mean_metrics():
    assert mean_metrics([{"recall@1": 1.0}, {"recall@1": 0.0}]) == {"recall@1": 0.5}
    assert mean_metrics([]) == {}


async def test_run_retrieval_evals_scores_and_skips():
    # A fake retriever keyed by query.
    corpus = {"q1": ["a", "b"], "q2": ["z"]}

    async def _retrieve(query: str) -> list[str]:
        return corpus[query]

    cases = [
        RetrievalEvalCase(id="c1", query="q1", relevant_chunk_ids=["a"]),  # hit@1
        RetrievalEvalCase(id="c2", query="q2", relevant_chunk_ids=["x"]),  # miss
        RetrievalEvalCase(id="c3", query="q1", relevant_chunk_ids=[]),  # skipped (no labels)
    ]
    report = await run_retrieval_evals(cases, retrieve=_retrieve, k_values=(1, 2))

    assert report.skipped == ["c3"]
    assert len(report.results) == 2
    # c1 hit@1 = 1.0, c2 hit@1 = 0.0 → mean 0.5
    assert report.aggregate["hit@1"] == pytest.approx(0.5)
    assert report.aggregate["recall@2"] == pytest.approx(0.5)  # c1: 1.0, c2: 0.0
