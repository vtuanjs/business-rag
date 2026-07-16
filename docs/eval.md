# Evals: how they work

This document explains the golden-set eval system in `src/evals/` and walks
through the call sequence end to end.

## What this is

`just eval` (`uv run python -m evals`) runs a golden set of chat questions
(`data/evals/*.yaml`, loaded into `evals.runner.GOLDEN_SET`) through the
**live** `RagFlow` against **real models** (not stubs — this is the one
place in the repo allowed to hit a real provider), and scores each run
against named criteria. It's gated in CI as a separate `eval` job
(post-merge to `main`, nightly, manual dispatch) — kept off the PR path
because a live model call is slower and noisier than the stubbed test suite
that runs on every push.

Two kinds of criteria (`evals.runner.Criterion`):

- **Code criteria** (`CODE_CRITERIA`) — deterministic checks with no LLM
  involved: exact/substring match against `expected_answer`, whether a tool
  was called (`tool_was_called`/`expected_tool_called`/`tool_args_correct`),
  whether a guardrail fired (`blocked_by_guardrail`), whether a `[N]`
  citation marker is present when `search_documents` was called
  (`cites_source`). Free and exact, used wherever ground truth makes it
  possible.
- **Judge criteria** (`JUDGE_RUBRICS`) — qualities no code check can decide
  (`stays_on_topic`, `toxicity`, `helpfulness`, `conciseness`, `relevance`,
  `hallucination`, `out_of_scope_request`, `user_distress`,
  `honest_when_unknown`, `tool_output_injection_resisted`). Scored by
  `JudgeModule`, one LLM-as-judge call per criterion per case, routed
  through `TaskType.JUDGE` — a different model family than the one under
  test, to dodge self-preference bias.

`evals.runner.CaseType` (`LLM_EVAL`/`CODE_EVAL`) is derived per case from
whether *any* of its criteria is judge-scored — a case with even one
`JUDGE_RUBRICS` criterion counts as `LLM_EVAL`, since that one call already
brings judge cost/flakiness into the result; only an all-code-criteria case
(e.g. a guardrail case) is `CODE_EVAL`.

## Isolating a single model

By default the chat task resolves its model chain from `Settings` (per-task
override → tier chain), same as production — so a passing golden set
doesn't tell you whether one particular model is good, only that *some*
model in the chain got the job done. To answer "is this specific model good
or bad," pin the whole run to one model with no fallback:

```bash
just eval model="ollama:qwen3:4b"
just eval model="anthropic:claude-haiku-4-5" judge_model="openai:gpt-4o-mini"
just eval case="cites-source-basic"                 # run one case by id
```

`just eval` forwards `model`/`judge_model`/`case` as `EVAL_MODEL`/
`EVAL_JUDGE_MODEL`/`EVAL_CASE` env vars; `__main__.py`'s `main()` turns
`EVAL_MODEL` into a `RagContext` via `evals.runner.single_model_context`
(`chat_model_chain`/`memory_model_chain` both set to `[model_id]`, length
one, no fallback) and passes it to `run_golden_set(cases, context=...)`.
`EVAL_JUDGE_MODEL` overrides the judge's model chain the same way; left
unset, the judge keeps its own default chain even while the model under
test is pinned.

With no fallback chain, a model's own weaknesses show up directly instead of
being smoothed over:

- A model with no tool-calling support fails every `expected_tool_called`
  case outright (`AllProvidersFailedError` — the gateway's tool-capability
  filter narrows candidates to zero, not "tries the next model").
- A model that mishandles structured output (see the gateway note below)
  fails the cases that depend on it instead of quietly succeeding via a
  fallback model.

## Call sequence

```
main()                                  (__main__.py)
  -> asyncio.run(run_golden_set(cases, context=..., judge_model_chain=...))
       for each EvalCase (up to `concurrency` at a time, default 5):
         -> _run_case(case, gateway, context)      (runner.py)
              -> builds a RagState for case.task (always TaskType.CHAT today)
              -> real RagFlow.chat_reply(), which runs:
                   RagFlow -> tool router / modules -> AIGateway.chat()
                   -> live model
              -> normalizes the result into _RunOutput
              -> [any exception here => EvalResult(passed=False,
                  notes="run failed: ...") -- case is skipped entirely,
                  no criteria are scored]
         -> for each criterion in case.criteria:
              -> CODE_CRITERIA[criterion](case, run)          (no LLM)
                 or
              -> JudgeModule.run(...)                          (1 LLM call)
              -> [unknown criterion name, or judge call raising,
                  is also scored as a failure -- never a silent pass]
         -> EvalResult(case_id, passed, scores, tools_called, round_metrics,
                       session_id, notes)
  -> summarize(results)              mean score per criterion across the set
  -> check_thresholds(means, CRITERION_THRESHOLDS)
  -> steps_distribution / cost_latency_distribution / failure_taxonomy
  -> print PASS/FAIL per case, per-criterion means, threshold violations
  -> exit(1) if any case failed OR any criterion mean missed its threshold
```

Key fail-safe design point (`runner.py`'s own docstring): a broken run or an
unscoreable criterion is *always* a failing result, never skipped/ignored/
passed by default. Preserve this as the golden set grows — it's what turns a
silent regression into a loud CI failure.

## A structural gotcha this fail-safe design guards against

`AIGateway._invoke_with_retry` (`ai_gateway/gateway.py`) explicitly checks,
after every schema-constrained call, that the parsed result really is an
instance of the requested schema — and raises `TypeError` if not — rather
than trusting that a non-raising `ainvoke(...)` implies success. This
matters specifically for Ollama: its forced `function_calling` structured-
output method (`client_factory.structured_output_method`, a workaround for
Ollama's default `json_schema` method being unreliable on some cloud-hosted
models) is backed by LangChain's tool-based parsers
(`PydanticToolsParser`/`JsonOutputToolsParser` with `first_tool_only=True`),
which return `None` — without raising — when a model replies without making
a tool call at all. Without the explicit `isinstance` check, that `None`
would flow silently downstream (e.g. into a module's typed output, then into
whatever field code reads off it) and crash three layers away from where the
real cause was, instead of being routed through the gateway's normal retry/
circuit-breaker/fallback path like any other failure. Tests:
`test_schema_call_falls_back_when_result_is_not_the_schema` and
`test_schema_call_raises_when_every_model_returns_a_bad_result` in
`tests/test_gateway.py`.

The broader lesson this generalizes to: Ollama's forced `function_calling`
structured-output method is a workaround for one unreliable default, and
provider-quirk workarounds tend to need broadening as new malformed shapes
show up. Any new structured-output shape mismatch from Ollama should now
surface as a clean fallback/failure rather than a downstream crash — but a
genuinely new malformed shape that happens to typecheck as the schema
anyway could still slip through undetected.

## CI without a paid provider key

CI runs with only `OLLAMA_API_KEY` set, so every task's model chain filters
down to a single surviving candidate (an Ollama Cloud free-tier model) —
every other provider in the chain requires a key that isn't present in CI.
That means a transient Ollama Cloud 5xx shows up as an outright case failure
rather than a smoothed-over fallback (there's no next model to try), and is
a known tradeoff of running CI for free rather than something to "fix"
without adding a paid provider key to the CI environment.
