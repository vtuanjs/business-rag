"""Shared example schema for the per-domain example packages below — the
`examples` counterpart of `tools.common`. Kept in its own
module (not `bank.py`) so a domain's `examples.py` can import just the type
without importing the aggregator, same reasoning as tools importing from
`tool_names` rather than `tools.__init__`.
"""

from pydantic import BaseModel

from modules.hint import HintOutput
from modules.solution import SolutionOutput
from tool_names import ToolDomain


class ExampleSpec(BaseModel):
    key: str
    question: str
    # `domain`/`grade` are stamped by `examples.loader.load_examples` from
    # the two directories an example's YAML file lives under
    # (`<domain>/<grade>/<key>.yaml`) — never authored in the file itself.
    # `grade` is `None` for an example filed under the `any/` grade
    # directory (applies to every grade), not a real grade value;
    # otherwise it's one of `examples.grades.GRADES`'s labels (a string,
    # e.g. `"6"`) — the *chain*, not this field, is what encodes ordering,
    # so retrieval can admit a lower grade's example for a higher-grade
    # student (never the reverse) without this field needing to be numeric.
    # `school` is plain optional metadata authored directly in a given
    # example's YAML (no ordering, no fixed vocabulary/directory level yet
    # — add one once a concrete set of values exists). All three are
    # retrieval filters `ExampleRetriever.retrieve` can narrow on,
    # mirroring the tool router's domain-scoped ranking.
    domain: ToolDomain | None = None
    grade: str | None = None
    school: str | None = None
    hint_output: HintOutput | None = None
    solution_output: SolutionOutput | None = None
