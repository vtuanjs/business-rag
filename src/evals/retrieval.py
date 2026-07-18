"""Retrieval-quality harness: run a labelled query set through the retrieval
pipeline and report recall@k / precision@k / hit@k / MRR / nDCG
(`evals.retrieval_metrics`). This is the "measure before you tune" tool — it's
what tells you whether the graph channel, query expansion, or an RRF/hops
change actually improves retrieval on *your* corpus, and lets you A/B two
configs by running the same set twice.

The runner takes an injected `retrieve` callable (query → ranked chunk ids), so
the metric/aggregation logic is testable offline with a fake retriever while
the real pipeline (`default_search_retriever`) wires the same
dense+sparse+graph+fusion+rerank path `search_documents` uses. A labelled case
is a query plus the chunk ids that *should* come back; build one by ingesting a
known corpus and recording the right chunk ids per question."""

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel, Field

from evals.retrieval_metrics import DEFAULT_K_VALUES, evaluate_one, mean_metrics

if TYPE_CHECKING:
    from settings import RagSettings

Retriever = Callable[[str], Awaitable[list[str]]]


class RetrievalRunConfig(BaseModel):
    """Per-eval-run retrieval config overrides. Every field is optional; only the
    ones set are applied over the live `RagSettings` (via `overrides()`), so an
    admin can A/B one knob at a time. These mirror the retrieval knobs on
    `RagSettings` (see `settings.py`); `k_values` is the metric cutoffs the run
    scores at rather than a retrieval knob."""

    graph_retrieval_enabled: bool | None = None
    query_expansion_enabled: bool | None = None
    hyde_enabled: bool | None = None
    query_expansion_max_queries: int | None = None
    retrieval_dense_limit: int | None = None
    retrieval_sparse_limit: int | None = None
    retrieval_rerank_top_k: int | None = None
    graph_retrieval_entity_limit: int | None = None
    graph_retrieval_hops: int | None = None
    graph_retrieval_chunk_limit: int | None = None
    k_values: list[int] | None = None

    def overrides(self) -> dict:
        """The non-None retrieval-setting fields, as a `RagSettings.model_copy`
        update dict. Excludes `k_values` (a metric cutoff, not a setting)."""
        return self.model_dump(exclude_none=True, exclude={"k_values"})


class RetrievalEvalCase(BaseModel):
    """One labelled retrieval case: a query and the chunk ids a correct
    retrieval must surface. `relevant_chunk_ids` empty → the case is skipped
    (nothing to score against)."""

    id: str
    query: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)


@dataclass
class RetrievalCaseResult:
    case_id: str
    query: str
    retrieved: list[str]
    metrics: dict[str, float]


@dataclass
class RetrievalReport:
    results: list[RetrievalCaseResult] = field(default_factory=list)
    aggregate: dict[str, float] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)  # case ids with no labels

    def format_console(self) -> str:
        lines = [f"Retrieval eval — {len(self.results)} scored, {len(self.skipped)} skipped", ""]
        for name, value in self.aggregate.items():
            lines.append(f"  {name:<14} {value:.3f}")
        return "\n".join(lines)


async def run_retrieval_evals(
    cases: Sequence[RetrievalEvalCase],
    *,
    retrieve: Retriever,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    concurrency: int = 5,
) -> RetrievalReport:
    """Runs `retrieve` for each labelled case, scores it, and macro-averages.
    Cases with no labels are skipped (not scored as zero) so they don't drag
    the mean. Concurrency-bounded, relying on the gateway's own circuit
    breaker/fallback to absorb the burst — same shape as `run_golden_set`."""
    scored = [c for c in cases if c.relevant_chunk_ids]
    skipped = [c.id for c in cases if not c.relevant_chunk_ids]
    semaphore = asyncio.Semaphore(concurrency)

    async def _one(case: RetrievalEvalCase) -> RetrievalCaseResult:
        async with semaphore:
            retrieved = await retrieve(case.query)
        metrics = evaluate_one(retrieved, set(case.relevant_chunk_ids), k_values=k_values)
        return RetrievalCaseResult(
            case_id=case.id, query=case.query, retrieved=retrieved, metrics=metrics
        )

    results = list(await asyncio.gather(*(_one(c) for c in scored)))
    aggregate = mean_metrics([r.metrics for r in results])
    return RetrievalReport(results=results, aggregate=aggregate, skipped=skipped)


def load_retrieval_cases(path: str | Path) -> list[RetrievalEvalCase]:
    """Parse a YAML or JSON list of `{id, query, relevant_chunk_ids}` cases."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text) if str(path).endswith((".yaml", ".yml")) else json.loads(text)
    return [RetrievalEvalCase.model_validate(item) for item in raw]


async def default_search_retriever(
    query: str,
    *,
    settings: "RagSettings | None" = None,
    principal_ids: list[tuple[str, str]] | None = None,
) -> list[str]:
    """The real retrieval pipeline as a `Retriever`: dense + sparse + graph +
    query expansion, RRF-fused and cross-encoder reranked, returning the ranked
    chunk ids — the *same* path (and the same shared core, `retrieve_chunks`)
    that `search_documents` runs, minus the citation formatting. Pass an
    overridden `settings` to A/B a retrieval config (channels/limits/expansion)
    without touching the process env; `None` uses the live settings. Imports are
    local so importing this module (e.g. for the pure harness in tests) doesn't
    drag in the retrieval stack."""
    from retrieval.pipeline import retrieve_chunks
    from settings import get_settings
    from storages.providers import get_chunk_store, get_entity_store
    from tools.documents.search import _expand_query

    settings = settings or get_settings()
    extra_queries = await _expand_query(query, settings)
    # Pass factories, not opened stores: the pipeline's concurrent channels each
    # need their own session (see `retrieve_chunks`).
    outcome = await retrieve_chunks(
        query,
        settings=settings,
        chunk_store_factory=get_chunk_store,
        entity_store_factory=get_entity_store,
        extra_queries=extra_queries,
        principal_ids=principal_ids,
    )
    return [r.chunk.id for r in outcome.rerank.results]


async def _main(path: str) -> int:
    cases = load_retrieval_cases(path)
    report = await run_retrieval_evals(cases, retrieve=default_search_retriever)
    print(report.format_console())
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the retrieval-quality eval harness.")
    parser.add_argument("dataset", help="Path to a YAML/JSON list of retrieval eval cases.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_main(args.dataset)))


if __name__ == "__main__":
    main()
