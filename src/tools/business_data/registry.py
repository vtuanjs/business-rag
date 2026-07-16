"""Admin-curated, read-only registry of business-data "views" — the
parameterized-query approach documented in `docs/adr/0011-curated-business-
data-tool.md`. A view is a fixed SQL template plus an allowlist of filter
columns; the model can never supply raw SQL, only a `view_name` and a
`filters` dict checked against that allowlist. Code is the source of truth
(same "code is source of truth, admin can toggle enabled" shape as
`tools.TOOL_REGISTRY`) — extend `BUSINESS_DATA_VIEWS` to add a view, then
`just sync-tools`.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ViewSpec:
    """One curated, read-only view. `sql` is a plain `SELECT` against a
    real table/view already present in the database — never built by string
    concatenation with caller input; `allowed_filters` names the columns a
    caller may filter on, each becoming a parameterized `column = :value`
    clause appended to `sql`'s `WHERE` (the template must not already end in
    a semicolon or a trailing `WHERE`)."""

    name: str
    description: str
    sql: str
    allowed_filters: tuple[str, ...] = field(default_factory=tuple)
    default_limit: int = 20
    max_limit: int = 200


# Empty by default — this project ships no assumed business schema. An
# operator registers their own real tables/views here, e.g.:
#
#   ViewSpec(
#       name="sales_by_quarter",
#       description="Total sales revenue per quarter.",
#       sql="SELECT quarter, region, revenue_usd FROM sales_quarterly",
#       allowed_filters=("region",),
#   )
BUSINESS_DATA_VIEWS: dict[str, ViewSpec] = {}
