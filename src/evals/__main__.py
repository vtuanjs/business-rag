"""Run the golden-set evals: `uv run python -m evals` (or `just eval`).

Runs against the live settings-driven stack (real models — with an empty
`.env` that means local Ollama), so results measure the actual system.
`GOLDEN_SET`/`CRITERION_THRESHOLDS` live in `evals.runner` (not
here) so `api.admin`'s admin-triggered run can share them without
importing a `__main__` module; this file is just the CLI wrapper around
them. Case *data* lives in `data/evals/*.yaml` (`evals.loader`), one file
per case; grow it from production usage as it accumulates, and add a case
for every incident.
"""

import asyncio
import os

from evals.runner import (
    CRITERION_THRESHOLDS,
    DEFAULT_EVAL_CONCURRENCY,
    GOLDEN_SET,
    EvalResult,
    check_thresholds,
    cost_latency_distribution,
    failure_taxonomy,
    run_golden_set,
    select_cases,
    single_model_context,
    steps_distribution,
    summarize,
)
from observability.alerts import send_alert


def main() -> None:
    model = os.environ.get("EVAL_MODEL")
    context = single_model_context(model) if model else None
    judge_model = os.environ.get("EVAL_JUDGE_MODEL")
    judge_model_chain = [judge_model] if judge_model else None
    case_ids = os.environ.get("EVAL_CASE")
    try:
        cases = select_cases(GOLDEN_SET, case_ids) if case_ids else GOLDEN_SET
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if model:
        print(f"Isolating model: {model}")
    if judge_model:
        print(f"Judge model: {judge_model}")
    if case_ids:
        print(f"Running case(s): {', '.join(c.id for c in cases)}")

    case_by_id = {c.id: c for c in cases}

    def print_result(result: EvalResult) -> None:
        status = "PASS" if result.passed else "FAIL"
        served_by = (
            f" [{result.provider}:{result.model}]" if not result.passed and result.model else ""
        )
        note = f" ({result.notes})" if result.notes else ""
        print(
            f"[{status}] {result.case_id}{served_by} ({result.duration_ms:.0f}ms){note}", flush=True
        )
        if result.passed:
            return
        # Failures are otherwise a one-liner with a truncated note — not
        # enough to debug from, and CI runs with no tracing configured
        # (OTEL_TRACING_ENABLED unset), so there's no session/trace to drill
        # into afterward either. Print everything the run captured, inline,
        # instead of relying on a lookup that won't exist there.
        if case := case_by_id.get(result.case_id):
            print(f"    task={case.task.value} question={case.question!r}", flush=True)
            if case.expected_answer:
                print(f"    expected_answer={case.expected_answer!r}", flush=True)
            if case.expected_tool or case.expected_tool_domain:
                print(
                    f"    expected_tool={case.expected_tool!r} "
                    f"expected_tool_domain={case.expected_tool_domain!r}",
                    flush=True,
                )
        if result.scores:
            scores = ", ".join(f"{k}={v:.2f}" for k, v in sorted(result.scores.items()))
            print(f"    scores: {scores}", flush=True)
        if result.tools_called:
            print(f"    tools_called: {result.tools_called}", flush=True)
        if result.output is not None:
            print(f"    output: {result.output!r}", flush=True)
        if result.round_metrics:
            for i, rm in enumerate(result.round_metrics):
                cost = f" cost=${rm.cost_usd:.6f}" if rm.cost_usd is not None else ""
                print(
                    f"    round {i}: model={rm.model_id} latency={rm.latency_ms:.0f}ms{cost}",
                    flush=True,
                )
        if result.session_id:
            print(f"    session_id={result.session_id}", flush=True)
        if result.error_traceback:
            print("    traceback:", flush=True)
            for line in result.error_traceback.rstrip().splitlines():
                print(f"      {line}", flush=True)

    concurrency = int(os.environ.get("EVAL_CONCURRENCY", DEFAULT_EVAL_CONCURRENCY))

    results = asyncio.run(
        run_golden_set(
            cases,
            context=context,
            judge_model_chain=judge_model_chain,
            on_result=print_result,
            concurrency=concurrency,
        )
    )
    failed = [r for r in results if not r.passed]
    means = summarize(results)
    print("\nPer-criterion mean score:")
    for criterion, score in means.items():
        print(f"  {criterion}: {score:.2f}")
    if steps := steps_distribution(results):
        print(
            f"\nSteps per tool-using task: mean={steps['mean']:.1f} "
            f"median={steps['median']:.1f} max={int(steps['max'])} (n={int(steps['count'])})"
        )
    if cost_latency := cost_latency_distribution(results):
        cost_part = (
            f", cost mean=${cost_latency['cost_mean_usd']:.6f} total=${cost_latency['cost_total_usd']:.4f}"
            if "cost_mean_usd" in cost_latency
            else ""
        )
        print(
            f"Per-round latency: mean={cost_latency['latency_mean_ms']:.0f}ms "
            f"max={cost_latency['latency_max_ms']:.0f}ms (n={int(cost_latency['rounds'])})"
            + cost_part
        )
    if taxonomy := failure_taxonomy(results):
        print("\nFailures by category:")
        for category, count in sorted(taxonomy.items(), key=lambda kv: -kv[1]):
            print(f"  {category}: {count}")
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")

    threshold_violations = check_thresholds(means, CRITERION_THRESHOLDS)
    if threshold_violations:
        print("\nThreshold violations:")
        for violation in threshold_violations:
            print(f"  {violation}")
        send_alert(
            "eval_threshold_violation",
            {"violations": threshold_violations, "model": model, "judge_model": judge_model},
        )

    raise SystemExit(1 if failed or threshold_violations else 0)


if __name__ == "__main__":
    main()
