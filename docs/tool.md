# 2-layer Tool Routing — explained by example

> There is no per-task allowlist. Every chat call searches the **entire**
> `ToolDomain` taxonomy — currently just `BUSINESS_DATA` — rather than a
> task first being granted a fixed set of domains. `task_tools` is a narrow
> escape hatch: set it to an explicit list of raw tool names and that call
> **skips routing entirely** and binds exactly those tools (used by the
> offline test suite, or to pin a tool without paying for a routing round
> trip). `search_documents` — the core RAG capability — is bound
> unconditionally on every call and has no `ToolDomain` of its own; it never
> goes through routing at all.

## 0. What this solves

Beyond the always-bound `search_documents` (hybrid retrieval over ingested
documents), the backend can expose curated, read-only lookups over
business data (`tools/business_data/`, `query_business_data`) and future
domains like it. The router's job is to decide, per query, whether one of
those domains applies *before* binding its tools to the main LLM call — so
the prompt doesn't have to carry every domain's tool schemas on every turn.

```
Router (Layer 1a: vector, over the WHOLE ToolDomain taxonomy) --> candidates
                                                            │
                                                            ▼
                                (Layer 1b: LLM confirms one of the candidates) --> confirmed domain
                                                                                    │
                                                                                    ▼
                                                          Layer 2 (vector search within that domain) --> raw tools
                                                                                    │
                                                                                    ▼
                                                          Main LLM binds raw tools directly + search_documents
```

## 1. Overview diagram

```mermaid
flowchart TD
    Q["User query: 'what was Q3 revenue by region?'"] --> B{task_tools has raw tool names\nfor this call?}
    B -- "yes (explicit override)" --> R0["resolve_tools(raw_tool_names) + search_documents\n— SKIPS routing entirely"]
    B -- "no (default — every call)" --> C["LAYER 1a: embed(query), query\nai_tool_domains (no domain filter)\nORDER BY cosine similarity\nLIMIT domain_retrieval_limit"]

    C --> D{Any candidates?}
    D -- "no (empty/unsynced catalog, DB/embedding error)" --> NOTFOUND["'Domain not found':\nbind ONLY search_documents\n+ inject CATEGORY_NOT_SUPPORTED_NOTICE\ninto the model's context"]
    D -- "yes, e.g. ['business_data']" --> E["LAYER 1b: RouterModule (LLM, structured output)\npicks only among the narrowed candidates"]

    E --> F{"domain_id valid?\n+ confidence >= threshold?"}
    F -- "null / hallucinated / low confidence / gateway error" --> NOTFOUND
    F -- "OK, e.g. domain = BUSINESS_DATA" --> G["LAYER 2: embed(query) again, query\nai_tools WHERE domain_id='business_data'\nORDER BY cosine similarity\nLIMIT tool_retrieval_limit"]

    G --> H{Any tool names returned?}
    H -- "no (DB/embedding error, empty catalog)" --> ESCONLY["'Layer 2 miss':\nbind ONLY search_documents\n(no notice — its presence is the signal)"]
    H -- "yes, e.g. ['query_business_data']" --> I[resolve_tools + search_documents]

    NOTFOUND --> Z["Main LLM binds directly, calls a tool if it wants\n— no sub-agent on any branch"]
    ESCONLY --> Z
    I --> Z
    R0 --> Z

    style C fill:#245,stroke:#08f
    style E fill:#245,stroke:#08f
    style G fill:#245,stroke:#08f
    style Z fill:#353,stroke:#0a0
    style NOTFOUND fill:#543,stroke:#a80
    style ESCONLY fill:#543,stroke:#a80
    style R0 fill:#345,stroke:#06a
```

There's only one branch point at the top: "is this call pinned to explicit
raw tool names?" If not, it always routes over the full catalog — there is
no "which domains is this task allowed to use" step.

## 2. Walking through a concrete example

Query: **"What was our Q3 revenue broken down by region?"**
Task: `chat` — with the default config (`task_tools` empty), so **no
override applies**.

### Step 1 — Is there a raw-tool-name override?

```python
# ToolRouter.select_tools(*, query, raw_tool_names=None)
if raw_tool_names:  # RagSettings.task_tools[CHAT] defaults to [] -> falsy
    return ToolSelection(tools=[*resolve_tools(raw_tool_names), search_documents])
# -> falls through to full-catalog routing
```

This override only fires when explicitly set (tests, or a
`TASK_TOOLS='{"chat": ["query_business_data"]}'`-style config) — not the
default behavior.

### Step 2 — Layer 1a: vector search over the whole `ai_tool_domains` table

```python
embedding = await embed_text("What was our Q3 revenue broken down by region?")
# SELECT domain_id FROM ai_tool_domains
# ORDER BY embedding <=> :query_embedding
# LIMIT domain_retrieval_limit   -- default 3, no WHERE domain_id IN (...)
```

Result: `["business_data"]` — a candidate list, not yet a decision. An
empty/unsynced/errored catalog returns `[]` and jumps straight to the
"domain not found" branch (step 4a) without calling `RouterModule`.

### Step 3 — Layer 1b: `RouterModule` confirms (structured output)

```json
{"reasoning": "This asks for a revenue figure from business data...", "domain_id": "business_data", "confidence": 0.92}
```

`confidence >= router_confidence_threshold` (default 0.6) and `domain_id`
is one of the candidates sent → domain confirmed. Otherwise → "domain not
found".

### Step 4a — "Domain not found" → search_documents-only + notice

```python
return ToolSelection(tools=[search_documents_tool], notice=CATEGORY_NOT_SUPPORTED_NOTICE)
```

`notice` is injected as a `SystemMessage` into the model's context — the
model decides whether to use `search_documents` or answer directly.

### Step 4b — Domain confirmed → Layer 2

```python
# SELECT name FROM ai_tools WHERE domain_id = 'business_data'
# ORDER BY embedding <=> :query_embedding LIMIT tool_retrieval_limit
```

Tools found → `[query_business_data, search_documents]`. None found
(empty/errored catalog) → just `[search_documents]`, no notice.

## 3. Why two catalogs need syncing (`just sync-tools`)

```mermaid
flowchart LR
    CodeG["Code: TOOL_DOMAIN_DESCRIPTIONS\n(taxonomy — description per ToolDomain)"] -- "just sync-tools" --> SyncG["embed(description)\nupsert into ai_tool_domains"]
    CodeT["Code: RAW_TOOLS_BY_DOMAIN\n(the @tools in each domain's tools.py)"] -- "just sync-tools" --> SyncT["embed(name+description)\nupsert into ai_tools"]
    SyncG --> DBG[("Postgres: ai_tool_domains\n(domain_id, description, embedding, enabled)")]
    SyncT --> DBT[("Postgres: ai_tools\n(name, domain_id, description, embedding, enabled)")]
    DBG -- "Layer 1a (no domain filter, enabled only)" --> RouterA["ToolRouter._retrieve_domain_candidates()"]
    DBT -- "Layer 2" --> RouterB["ToolRouter._retrieve()"]
    RouterA --> RouterModule["RouterModule confirms (Layer 1b)"]
    RouterModule --> RouterB
    RouterB -- "tool name" --> Registry["TOOL_REGISTRY\n(name -> callable Python tool)"]
    Registry --> LLM["Main LLM calls the real tool"]
```

Adding a new domain never requires editing any task's `task_tools` — just:
(1) new package + `ToolDomain` member + `tools/__init__.py`'s
`_CATALOG_DOMAINS` entry in code, (2) run `just sync-tools`. That domain is
immediately routable by every call that uses the router (currently, chat is
the only such call).

`AiTool`/`AiToolDomain` rows also carry an admin-owned `enabled` flag
(`PATCH /admin/tools/{name}` / `/admin/tool-domains/{domain_id}`) — a
production kill switch independent of code/deploy state. Both Layer 1a and
Layer 2 filter disabled rows out at the SQL `WHERE` before ranking, and
`sync_tool_catalog` never touches this field, so a re-sync can't silently
re-enable something an admin turned off.

## 4. Outcome summary across every branch

| Condition | Tools bound to the main LLM | Notice? |
|---|---|---|
| `task_tools` for this call has explicit raw tool names (override) | Exactly those tools + `search_documents`, **routing skipped** | No |
| Layer 1a: empty/unsynced catalog, DB/embedding error | Only `search_documents` | **Yes** — "category not supported" |
| Layer 1b: `domain_id = null` / unknown id / low confidence / gateway error | Only `search_documents` | **Yes** |
| Layer 1b confirms a domain, Layer 2 returns tool names | Narrowed raw tools + `search_documents` | No |
| Layer 1b confirms a domain, but Layer 2 is empty/errored | Only `search_documents` | No |

`search_documents` is present in **every** row above — it is bound
unconditionally, regardless of routing outcome. There's no "which domains
is this task granted" concept anymore: every call routes over the whole
`ToolDomain` taxonomy, unless explicitly overridden by raw tool names.

On a confident domain match (`ToolSelection.domain_matched`), `chat_reply`
additionally nudges the round-0 call with `tool_choice="required"` (honored
by OpenAI-wire/Anthropic providers, silently ignored by Ollama) and emits a
deterministic `tool_compliance` score — but doesn't force a tool call in
code if the model still skips it; a query with no relevant tool/document
match just gets an honest answer (or refusal).

The *infrastructure* half of the two degraded branches above (embedding/DB
error, or Layer 1b's model chain exhausted) also emits a `router_degraded`
OTel score (`CATEGORICAL`, the cause as its value) so a silent routing
collapse shows up on a dashboard instead of only appearing as a missing
`tool_compliance` score. A correct "no domain fits" verdict does not emit
it.

## 5. Test suite: why one autouse fixture is enough

`tests/conftest.py` has an `autouse=True` fixture that stubs `embed_text` to
return `None` by default for **every** test — otherwise any test that
doesn't set a raw-tool-name override would trigger real Layer 1a/1b/2
routing: loading a real sentence-transformers model and opening a real
Postgres connection (violating this project's offline-test rule). Both
`ToolDomainCatalogStore.retrieve` and `ToolCatalogStore.retrieve` return
`[]` as soon as `embedding is None`, before touching the session/query — so
stubbing this one function is enough to put every test deterministically on
the "domain not found" (search_documents-only) branch, no real I/O needed.
Tests that want real routing behavior (`tests/test_tool_router.py`)
monkeypatch `embed_text` back to a real vector, overriding the default
fixture.
