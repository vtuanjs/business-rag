# 0011 — Curated business-data tool: parameterized views, not free-form SQL

## Context

Beyond unstructured document search (`search_documents`), a business RAG assistant is often
also asked questions answerable from structured data (a sales table, a customer record). The
obvious shape — let the model write SQL — was deliberately not built: an LLM-generated `SELECT`
against a live database is a standing SQL-injection/exfiltration risk (a model can be prompted,
directly or via injected document content, to read tables it shouldn't), and there is no
per-deployment schema to design against generically.

## Decision

`tools.business_data` implements one tool, `query_business_data(view_name, filters)`, against a
code-defined registry (`tools.business_data.registry.BUSINESS_DATA_VIEWS`) of `ViewSpec`s — each
a fixed, hand-authored `SELECT` plus an explicit allowlist of filter columns. The model can only
choose a `view_name` and supply `column: value` equality filters checked against that view's
allowlist; the SQL text itself is never model-generated or string-concatenated with caller input
— filters are always bound parameters.

The registry ships empty: this project has no assumed business schema. An operator extends
`BUSINESS_DATA_VIEWS` with their own real tables/views, then runs `just sync-tools` to register
it with the 2-layer tool router (`ToolDomain.BUSINESS_DATA`) same as any other tool domain.

## Consequences

- No SQL injection surface: a `ViewSpec.sql` is authored by a developer, reviewed like any other
  code change; the only caller-controlled values are bound parameters.
- No accidental data exposure: a table/view not registered as a `ViewSpec` is simply unreachable
  — there is no generic "list tables"/"describe schema" capability.
- This is deliberately an MVP, not a full curated-data platform: no per-row/per-tenant ACL (unlike
  `document_acl` for documents), no aggregate/join builder, no pagination beyond a fixed
  `LIMIT`. Extending it (a real read-only DB role, tenant-scoped views, richer filter operators)
  is a natural next step once a concrete deployment's data-access requirements are known — left
  open deliberately rather than guessed at.
- Unlike `search_documents` (unconditionally bound on every chat call — the core RAG capability),
  `query_business_data` is routed normally through the 2-layer router: it's optional, its
  usefulness depends entirely on whether an operator has registered any views.
