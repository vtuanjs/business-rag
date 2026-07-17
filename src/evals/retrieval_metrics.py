"""Standard information-retrieval metrics over a ranked result list, with
binary relevance (a retrieved id is either in the labelled relevant set or
not). Pure functions — no I/O, no models — so they're the testable core of the
retrieval-quality harness (`evals.retrieval`). These are what let you *measure*
whether a retrieval change (adding the graph channel, query expansion, tuning
RRF/hops) actually helps on a labelled query set, rather than guessing.

Convention: `retrieved` is ranked best-first; `relevant` is the ground-truth
set of ids that *should* be retrieved for the query. An empty `relevant` set
means the case has no labels — the metrics return 0.0 (an unanswerable case),
and the harness excludes such cases rather than letting them drag the mean."""

import math
from collections.abc import Sequence

# Default cutoffs reported by the harness — @1 (is the very top hit right?),
# @5 (the reranked window `search_documents` keeps), @10 (broader recall).
DEFAULT_K_VALUES: tuple[int, ...] = (1, 5, 10)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant ids that appear in the top-`k` retrieved."""
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    return len(top & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the top-`k` retrieved that are relevant (divided by `k`,
    the standard definition — a short result list is penalised for the empty
    slots)."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    return len(set(top) & relevant) / k


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant id is in the top-`k`, else 0.0 — "did retrieval
    surface *anything* useful in the window the model sees?"."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / (rank of the first relevant id), or 0.0 if none — averaged across
    cases this is MRR, "how high is the first good result on average?"."""
    for i, rid in enumerate(retrieved, start=1):
        if rid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain at `k` with binary gains —
    rewards putting relevant ids earlier, normalised against the best possible
    ordering so it's comparable across queries with different numbers of
    relevant ids."""
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 1) for i, rid in enumerate(retrieved[:k], start=1) if rid in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_one(
    retrieved: Sequence[str],
    relevant: set[str],
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[str, float]:
    """Every metric for one query, keyed `recall@k`/`precision@k`/`hit@k` per
    cutoff plus `mrr` and `ndcg@<max k>`."""
    max_k = max(k_values)
    metrics: dict[str, float] = {"mrr": reciprocal_rank(retrieved, relevant)}
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved, relevant, k)
        metrics[f"hit@{k}"] = hit_rate_at_k(retrieved, relevant, k)
    metrics[f"ndcg@{max_k}"] = ndcg_at_k(retrieved, relevant, max_k)
    return metrics


def mean_metrics(per_case: Sequence[dict[str, float]]) -> dict[str, float]:
    """Macro-average each metric across cases (every case weighted equally).
    Empty input → empty dict."""
    if not per_case:
        return {}
    keys = per_case[0].keys()
    return {key: sum(case[key] for case in per_case) / len(per_case) for key in keys}
