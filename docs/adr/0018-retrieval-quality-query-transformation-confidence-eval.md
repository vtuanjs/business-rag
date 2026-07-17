# 0018 — Retrieval quality: query transformation, confidence gating, retrieval eval

## Context

After the hybrid stack (dense + sparse + graph, RRF-fused, cross-encoder reranked; ADR 0012, 0017),
the remaining retrieval gains were no longer on the *algorithm* side but on the *query* side and the
*measurement* side. Three gaps:

1. **The query is taken as-is.** The model passes one query string to `search_documents`; retrieval
   is only as good as that phrasing. Under-specified or multi-part questions retrieve poorly even
   with a strong index.
2. **Retrieval confidence is measured but unused.** `search_documents` already emits a
   `retrieval_confidence` score (the top reranked relevance), but nothing acts on it — a weak
   retrieval and a strong one are treated identically, so the model can answer confidently from a
   near-miss.
3. **No retrieval metric.** Evals score the final *answer*, not retrieval. Every retrieval change
   (adding the graph channel, tuning hops/RRF) was shipped on belief, not measurement.

## Decision

Three additions, each config-gated so it can be measured on/off:

**Query transformation** (`modules.query_expansion`, `TaskType.QUERY_EXPANSION`, LIGHT). One cheap
LLM call rewrites/decomposes the query into alternates and drafts a hypothetical answer passage
(HyDE). `search_documents` dense-searches each alternate and the HyDE passage *in addition to* the
original, and RRF-fuses everything with the dense/sparse/graph channels. Best-effort: a failed
expansion falls back to the original query alone. `query_expansion_enabled` (default on),
`query_expansion_max_queries`, `hyde_enabled`.

**Confidence gating** (`retrieval_min_confidence`, default **off**). When set and a real
cross-encoder rerank ran, if the top score is below the threshold, the result handed to the model is
prefixed with a caution note (hedge/abstain rather than answer from a weak match) and a
`retrieval_low_confidence` trace score is emitted. It **never drops passages** — a mis-set threshold
only adds an unnecessary caveat, never removes recall. Default off because the right threshold is on
the reranker's own score scale and must be tuned from observed `retrieval_confidence` scores;
enabling it blindly would make the model over-hedge.

**Retrieval eval** (`evals.retrieval_metrics` + `evals.retrieval`, `just eval-retrieval`). Standard
IR metrics (recall@k, precision@k, hit@k, MRR, nDCG) over a labelled query→relevant-chunk set. The
metric functions are pure and unit-tested; the runner takes an injected retriever (fake in tests,
the real dense+sparse+graph+rerank pipeline in `default_search_retriever`), so measuring a change is
"run the set twice with the flag flipped and compare."

## Consequences

- **Query transformation adds one LIGHT LLM call and N extra dense searches per `search_documents`
  call.** That's real added latency/cost on the hot path — the reason it's a LIGHT task with a
  capped alternate count, and toggleable. HyDE and multi-query overlap in what they recover; keeping
  both is cheap (they share the one expansion call) and they fail independently.
- **Confidence gating is a nudge, not a filter.** It informs the model; it doesn't decide. That's
  deliberate — dropping weak-but-only matches would hurt more than it helps, and the threshold is
  un-knowable without per-corpus tuning. The honest value is the *mechanism* + the observable
  `retrieval_low_confidence` score; a deployment tunes the threshold from its own traces.
- **Retrieval eval needs labels + a live corpus**, so it's a manual harness (like `just eval`), not
  a CI gate yet. The pure metrics are the reusable core; wiring a labelled set into CI once one
  exists is the natural follow-up. Without this, the graph/query-expansion work above couldn't be
  honestly validated — which is exactly why it's here.
- Deliberately not built: learned/RRF-weighted channel fusion (all channels weighted equally),
  answer-grounded query rewriting using the conversation (the tool already asks the model for a
  self-contained query), and retrieval-eval-in-CI. All are natural next steps once a labelled set
  exists to tune against.
