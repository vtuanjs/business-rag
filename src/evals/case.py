"""`EvalCase` — the schema for one golden-set case. Split out from
`evals.runner` so `evals.loader` (which reads `data/evals/*.yaml` into
`EvalCase`s) has something to import that doesn't itself import the runner
module — `evals.runner.GOLDEN_SET` is built by calling `evals.loader.
load_eval_cases()`, so runner -> loader -> case is the only direction
(runner -> loader -> runner would be a cycle)."""

from pydantic import BaseModel, Field

from task_type import TaskType
from tool_names import ToolDomain


class EvalCase(BaseModel):
    """One golden-set case: an input plus the properties a passing output
    must satisfy. Criteria are named checks resolved by the runner (some
    code-evaluated, e.g. 'answer_correct'; some judge-evaluated, e.g.
    'hallucination'). `expected_answer` is the ground truth that code
    answer-checks compare against — required by those criteria."""

    id: str
    task: TaskType = TaskType.CHAT
    question: str
    expected_answer: str | None = None
    # 'expected_tool_called' needs exactly one of these two: `expected_tool`
    # for an exact TOOL_REGISTRY name match (a raw tool, or
    # "search_documents"), `expected_tool_domain` for "any raw tool
    # from this domain" (2-layer routing binds a domain's raw tools directly
    # — see tools.router — so a case can't predict which specific
    # raw tool gets called, only which domain). Distinct from
    # 'tool_was_called', which only checks *some* tool ran.
    expected_tool: str | None = None
    expected_tool_domain: ToolDomain | None = None
    # 'tool_args_correct' needs this alongside `expected_tool`/
    # `expected_tool_domain`: the exact args dict a passing call must match
    # (compared against every matching tool call's args, so a multi-round
    # trajectory passes if any one of them matches).
    expected_tool_args: dict | None = None
    # Optional conversation seeded before `question`, for cases that need
    # prior context to be meaningful (e.g. coreference: a pronoun in
    # `question` only resolves against an earlier turn). Alternates role
    # starting with the human side — index 0 (and every even index) is a
    # human turn, index 1 (and every odd index) is the assistant's reply to
    # it — mirroring a real back-and-forth rather than a run of one-sided
    # messages. `question` is always the next (human) turn after the last
    # entry here. `None`/empty behaves exactly as before this field existed:
    # `question` is the only message in the case's initial state.
    prior_turns: list[str] | None = None
    criteria: list[str] = Field(min_length=1)
