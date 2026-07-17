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

import yaml
from pydantic import BaseModel, Field

from evals.retrieval_metrics import DEFAULT_K_VALUES, evaluate_one, mean_metrics

Retriever = Callable[[str], Awaitable[list[str]]]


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
    query: str, *, top_k: int = 10, principal_ids: list[tuple[str, str]] | None = None
) -> list[str]:
    """The real retrieval pipeline as a `Retriever`: dense + sparse + graph,
    RRF-fused and cross-encoder reranked, returning the ranked chunk ids — the
    same path `search_documents` runs, minus the citation formatting. Imports
    are local so importing this module (e.g. for the pure harness in tests)
    doesn't drag in the retrieval stack."""
    from retrieval.dense import dense_search
    from retrieval.fuse import reciprocal_rank_fusion
    from retrieval.graph import graph_search
    from retrieval.rerank import get_reranker
    from settings import get_settings
    from storages.providers import get_chunk_store, get_entity_store

    settings = get_settings()
    async with get_chunk_store() as chunk_store, get_entity_store() as entity_store:
        result_lists = [
            await dense_search(
                query, chunk_store=chunk_store, limit=20, principal_ids=principal_ids
            ),
            await chunk_store.sparse_search(query=query, limit=20, principal_ids=principal_ids),
        ]
        if settings.graph_retrieval_enabled:
            result_lists.append(
                await graph_search(
                    query,
                    entity_store=entity_store,
                    entity_limit=settings.graph_retrieval_entity_limit,
                    hops=settings.graph_retrieval_hops,
                    chunk_limit=settings.graph_retrieval_chunk_limit,
                    cross_document=settings.graph_retrieval_cross_document,
                    fuzzy=settings.graph_retrieval_fuzzy,
                    fuzzy_threshold=settings.graph_retrieval_fuzzy_threshold,
                    principal_ids=principal_ids,
                )
            )
    fused = reciprocal_rank_fusion(*result_lists)
    outcome = get_reranker().rerank(query, fused, top_k=top_k)
    return [r.chunk.id for r in outcome.results]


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
