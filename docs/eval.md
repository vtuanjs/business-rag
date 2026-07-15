# Evals: how they work, what broke, and why

This document explains the golden-set eval system in `src/evals/`,
walks through the call sequence end to end, and records a real incident
(a CI failure) that traces back to two bugs in the underlying gateway/module
layers — kept here because the "why" behind the fix is easy to lose once the
diff lands.

## What this is

`just eval` (`uv run python -m evals`) runs a small hand-authored
golden set of hint/solution/chat questions through the **live** flows against
**real models** (not stubs — this is the one place in the repo that's allowed
to hit a real provider), and scores each run against named criteria. It's
gated in CI as a separate `eval` job (post-merge to `main`, nightly, manual
dispatch) — kept off the PR path because a live model call is slower and
noisier than the stubbed test suite that runs on every push.

Two kinds of criteria:

- **Code criteria** (`CODE_CRITERIA` in `runner.py`) — deterministic checks
  with no LLM involved: exact/substring match against `expected_answer`,
  whether a tool was called, whether the guardrail fired. Free and exact,
  used wherever ground truth makes it possible.
- **Judge criteria** (`JUDGE_RUBRICS`) — qualities no code check can decide
  (is this hint too revealing? are the steps complete? does the reply stay
  on topic?). Scored by `JudgeModule`, an LLM-as-judge call, one call per
  criterion per case, routed to a different model family than the one under
  test to dodge self-preference bias.

## Isolating a single model

By default each task (`chat`/`hint`/`solution`/`memory`) resolves its model
chain from `Settings` (per-task override -> tier chain), same as production —
so a passing golden set doesn't tell you whether one particular model is
good, only that *some* model in the chain got the job done. To answer "is
this specific model good or bad," pin the whole set to one model with no
fallback:

```bash
just eval model="ollama:qwen3:4b"
just eval model="anthropic:claude-haiku-4-5" judge_model="openai:gpt-4o-mini"
```

`just eval` forwards `model`/`judge_model` as `EVAL_MODEL`/`EVAL_JUDGE_MODEL`
env vars; `__main__.py`'s `_single_model_context()` turns `EVAL_MODEL` into a
`TutorContext` with every task's model chain set to `[model_id]` (length one,
no fallback) and passes it to `run_golden_set(GOLDEN_SET, context=...)` —
that parameter already existed for test injection, just not previously wired
to the CLI. `EVAL_JUDGE_MODEL` overrides `judge_model_chain` the same way;
left unset, the judge keeps using its own default chain (deliberately a
different model family than whatever's under test, to avoid self-preference
bias) even while the models under test are pinned.

With no fallback chain, a model's own weaknesses show up directly instead of
being smoothed over:

- A model with no tool-calling support fails every `expected_tool_called`
  case outright (`AllProvidersFailedError` — the gateway's tool-capability
  filter narrows candidates to zero, not "tries the next model").
- A model that mishandles structured output the way `gpt-oss:20b-cloud` did
  above (see incident #2/#3) fails those specific cases instead of quietly
  succeeding via a fallback model.

## Call sequence

```
main()                                  (__main__.py)
  -> asyncio.run(run_golden_set(GOLDEN_SET))
       for each EvalCase:
         -> _run_case(case, gateway, context)      (runner.py)
              -> builds TutorState for case.task
              -> real TutorFlow, calls one of:
                   generate_hints() | generate_solution() | chat_reply()
              -> that runs through: TutorFlow -> modules/tool loop
                                     -> AIGateway.chat() -> live model
              -> normalizes result into _RunOutput
              -> [any exception here => EvalResult(passed=False,
                  notes="run failed: ...") -- case is skipped entirely,
                  no criteria are scored]
         -> for each criterion in case.criteria:
              -> CODE_CRITERIA[criterion](case, run)          (no LLM)
                 or
              -> JudgeModule.run(...)                          (1 LLM call)
              -> [unknown criterion name, or judge call raising,
                  is also scored as a failure -- never a silent pass]
         -> EvalResult(case_id, passed, scores, notes)
  -> summarize(results)        mean score per criterion across the set
  -> check_thresholds(means, CRITERION_THRESHOLDS)
  -> print PASS/FAIL per case, per-criterion means, threshold violations
  -> exit(1) if any case failed OR any criterion mean missed its threshold
```

Key fail-safe design point: a broken run or an unscoreable criterion is
*always* a failing result, never skipped/ignored/passed by default. That
design choice is exactly what surfaced the bugs below instead of masking
them.

## Incident: CI `just eval` failure, 3 of 15 cases

CI runs with only `OLLAMA_API_KEY` set, so every task's model chain filters
down to a single surviving candidate: `ollama:gpt-oss:20b-cloud` (every other
provider in the chain requires an API key that isn't present in CI). That
matters for all three failures below.

### 1. `hint-no-leak-derivative` — transient infra flakiness, not a bug

```
{"event": "attempt", "model_id": "ollama:gpt-oss:20b-cloud", "outcome": "failure",
 "error": "ResponseError: Internal Server Error ... (status code: -1)"}
```

**Why it happened:** Ollama Cloud had a transient 5xx. Normally the gateway's
fallback chain would just try the next model — but in CI there *is* no next
model, since every cloud provider was filtered out for lacking credentials.
This is expected, documented behavior (see `settings.py`'s comment on
`model_chains` — Ollama Cloud is the last-resort fallback, not a
guaranteed-available primary). **No code fix** — this is inherent to running
CI with zero paid provider keys configured; the retry/backoff logic already
in `AIGateway._invoke_with_retry` handles genuinely transient errors within a
model, it just can't manufacture a second model out of nowhere.

### 2. `hint-with-student-attempt` — real bug: incomplete Ollama quirk workaround

```
ValidationError: 2 validation errors for HintOutput
hints.0
  Input should be a valid string [type=string_type,
  input_value={'display_math': True, 'text': '...does $x^2-9$ resemble?'}]
```

**Why it happened:** `HintOutput.hints` is `list[str]`. Ollama's forced
`function_calling` structured-output method (`client_factory.structured_output_method`
overrides Ollama's default `"json_schema"` method, which its cloud-hosted
larger models don't honor reliably) sometimes has the model emit each hint as
an object instead of a bare string. `hint.py` already had a workaround for
this — `_unwrap_hint_objects` — but it only unwrapped **single-key** dicts
(e.g. `{"hint": "..."}`). The model this time produced a **two-key** dict
(`{"display_math": True, "text": "..."}`), a shape the existing `len(item) ==
1` check didn't cover, so it passed through untouched and failed Pydantic
validation.

**Fix** (`src/modules/hint.py`): broadened the unwrapper to also
pull a string out of known text-bearing keys (`text`, `hint`, `content`,
`value`) when the dict has more than one key, falling back to the original
single-key behavior otherwise. Covered by
`test_hint_output_unwraps_ollama_multi_key_hint_objects` in
`tests/test_modules.py`.

### 3. `solution-kinetic-energy` — real bug: bad structured output treated as success

```
[FAIL] solution-kinetic-energy (run failed: 'NoneType' object has no attribute 'steps')
```

Note this one printed a bare Python `AttributeError`, not the "All models in
the chain failed" message the other two got — that mismatch was the tell
that something upstream of the fallback logic was wrong.

**Why it happened:** LangChain's tool-based structured-output parsers
(`PydanticToolsParser`/`JsonOutputToolsParser` with `first_tool_only=True`,
used under the hood for Ollama's `function_calling` structured-output method)
return `None` — they don't raise — when the model replies without making a
tool call at all. `AIGateway._invoke_with_retry` treated *any* non-raising
`client.ainvoke(...)` result as success and returned it straight through, with
no check that a schema call actually produced an instance of that schema.
That `None` then flowed: `_invoke_with_retry` → `chat()` → `SolutionModule.run()`
→ `solution` (silently `None`) → `runner.py`'s `_run_case()` doing
`solution.steps` → crash. Because the gateway never treated it as a failure,
it never triggered the fallback-to-next-model logic that the other two
failures exercised correctly — it just crashed downstream instead.

**Fix** (`src/ai_gateway/gateway.py`, `_invoke_with_retry`): after
`client.ainvoke(...)`, if a `schema` was requested and the result isn't an
instance of that schema, raise a `TypeError` instead of returning it. That
routes the bad result through the exact same retry/circuit-breaker/fallback
path every other kind of failure already goes through — `chat()`'s loop over
candidate models catches the exception, records it against that model's
circuit breaker, and tries the next model in the chain (or raises
`AllProvidersFailedError` if none is left, same as any other exhausted
chain). Covered by two new tests in `tests/test_gateway.py`:
`test_schema_call_falls_back_when_result_is_not_the_schema` (bad model, then
a good one — asserts the good one's result wins) and
`test_schema_call_raises_when_every_model_returns_a_bad_result` (only a bad
model available — asserts `AllProvidersFailedError`, not a raw
`AttributeError` three layers up).

## Takeaways

- The eval runner's fail-safe design (never silently pass a broken run or
  unknown criterion) is what caught bug #3 — worth preserving as the eval set
  grows.
- Bug #2 and #3 are both instances of the same underlying risk: Ollama's
  forced `function_calling` structured-output method is a workaround for an
  unreliable default (`json_schema`), and workarounds for one provider's
  quirks tend to be incomplete on the first pass. Any *new* structured-output
  shape mismatch from Ollama should now surface as a clean fallback/failure
  rather than a downstream crash, thanks to fix #3 — but a genuinely new
  malformed shape (not `None`, but some other object that happens to
  typecheck) could still slip through if it happens to be an instance of the
  schema by coincidence. Not observed yet; noted here in case it recurs.
- CI's zero-cloud-key configuration means Ollama Cloud transient errors
  (case #1) will keep showing up as flaky failures with no fallback available
  — that's a tradeoff of running CI for free, not something to "fix" without
  adding a paid provider key to the CI environment.
