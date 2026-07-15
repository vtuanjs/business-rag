"""Evaluation harness (ai.md §5: golden datasets, LLM-as-judge).

Golden-set cases (`EvalCase`) run through the live flows and are scored
against named criteria: deterministic code checks where ground truth allows
(answer correctness, hint leakage, tool usage, guardrail blocks) and an
LLM-as-judge module for qualities code can't decide (hint progressiveness,
step completeness, pedagogy). `just eval` runs the seed set in
`evals/__main__.py`; `summarize` gives the per-criterion means CI
thresholds gate on.

Non-goals here: RAG metrics (no retrieval in this app yet). If/when a
retrieval layer lands, RAGAS-style context metrics join this package.
"""

from evals.runner import EvalCase, EvalResult, run_golden_set, summarize

__all__ = ["EvalCase", "EvalResult", "run_golden_set", "summarize"]
