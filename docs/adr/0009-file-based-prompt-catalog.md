# 0009 — Prompt text moved to `data/prompts/*.yaml`, mirrored (not sourced) from Postgres

## Context

Every system prompt (`chat`, `hint`, `solution`, `summary`, `escalation`, `router`, `judge`) used to live as a `DEFAULT_*_PROMPT` Python string constant next to its module. Editing one meant a code change and a deploy, and there was no single place to see every prompt at once. A future admin web UI needs to list/browse prompts without importing Python — the same problem `evals.catalog`/`examples.catalog` already solved for eval cases and few-shot examples.

Two designs were on the table: make Postgres the runtime source of truth (an admin edit takes effect immediately, no deploy), or keep a file the source of truth and use the DB purely as a browsable mirror. The former requires a DB round-trip (or cache-with-invalidation) on every module call and turns "what prompt is live" into a question only the database can answer — a bigger blast-radius change than the problem (a browsable catalog) requires.

## Decision

Prompt text lives in `data/prompts/<name>.yaml` (`name`/`description`/`prompt` fields), one file per prompt. `prompts.loader.load_prompt(name)` reads and caches it for process lifetime; each module keeps its `DEFAULT_*_PROMPT` constant (`DEFAULT_HINT_PROMPT = load_prompt("hint").prompt`, etc., plus `agents.context.DEFAULT_CHAT_PROMPT`) so every other call site — `TutorContext`'s `langgraph_type: "prompt"` fields, `ModuleConfig` builders, `evals.runner`'s judge — is unchanged.

`prompts.catalog.sync_prompts` (`just sync-prompts`) mirrors the files into a `prompts` table (`storages.postgres.SyncedPrompt`), content-hash-skipped per row, same shape as `evals.catalog.sync_evals` minus the embedding step (prompts aren't retrieved by similarity — a future admin UI just lists them). **The DB is never read back into a live call.** Files are the runtime source of truth; the table is read-only tooling.

## Consequences

- Editing a prompt is a file change + `just sync-prompts` (to keep the dashboard mirror current) + a restart to pick it up — no live-edit-takes-effect-immediately path. If that's ever needed, it's a distinct, larger change (DB-as-source-of-truth, with caching/invalidation) — not assumed here.
- `data/prompts/*.yaml` must ship wherever the app runs, not just get synced into Postgres — the production image (`Dockerfile`) copies it explicitly alongside `src/`.
- `prompts/` is a new tutor-domain package (`.claude/rules/architecture.md`): it may be imported by `modules/`, `agents/context.py`, `tools/escalation/agent.py`, `evals/runner.py`, but must not import back up into any of them.
- Router/escalation/judge prompts still have no `TutorContext` override path (hardcoded in their `ModuleConfig` builder) — this change didn't add one; it only relocated where their default text is authored.
