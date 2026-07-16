"""Curated, read-only access to business data tables/views. One tool,
`query_business_data`, takes a `view_name` (from the fixed
`BUSINESS_DATA_VIEWS` registry) plus a `filters` dict checked against that
view's `allowed_filters` — never free-form SQL from the model. See
`docs/adr/0011-curated-business-data-tool.md`.
"""

import sqlalchemy as sa
from langchain_core.tools import BaseTool, tool

from pkg.utils import wrap_untrusted_data
from storages.postgres.session import new_session_factory
from tools.business_data.registry import BUSINESS_DATA_VIEWS


@tool
async def query_business_data(view_name: str, filters: dict[str, str] | None = None) -> str:
    """Query a curated, read-only business-data view by name. `filters` is a
    dict of column=value equality filters, restricted to that view's
    allowlisted filter columns — an unknown view name or filter column
    returns an error string rather than running anything. Returns up to the
    view's row limit as a simple text table."""
    view = BUSINESS_DATA_VIEWS.get(view_name)
    if view is None:
        available = ", ".join(sorted(BUSINESS_DATA_VIEWS)) or "none registered"
        return f"Error: unknown view {view_name!r}. Available views: {available}."

    filters = filters or {}
    unknown_filters = set(filters) - set(view.allowed_filters)
    if unknown_filters:
        return (
            f"Error: {view_name!r} does not allow filtering on "
            f"{', '.join(sorted(unknown_filters))}."
        )

    where_clauses = [f"{column} = :{column}" for column in filters]
    sql = view.sql
    if where_clauses:
        sql = f"{sql} WHERE {' AND '.join(where_clauses)}"
    sql = f"{sql} LIMIT :limit"

    try:
        async with new_session_factory()() as session:
            result = await session.exec(
                sa.text(sql).bindparams(**filters, limit=view.default_limit)
            )
            rows = result.mappings().all()
    except Exception as exc:  # noqa: BLE001 — the tool must never raise into the model loop
        return f"Error: query against {view_name!r} failed: {exc}"

    if not rows:
        return wrap_untrusted_data("No rows found.")
    header = ", ".join(rows[0].keys())
    lines = [header] + [", ".join(str(v) for v in row.values()) for row in rows]
    return wrap_untrusted_data("\n".join(lines))


RAW_TOOLS: list[BaseTool] = [query_business_data]
