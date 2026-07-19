#!/usr/bin/env bash
# Force `.env` (then `.env.local`, which wins on conflict) to override any
# stale ambient export in the calling shell.
#
# Why this exists: `just`'s `set dotenv-load := true` and `uv run --env-file`
# both follow standard dotenv semantics — an already-exported variable wins
# over the file, the file only fills in what's *missing*. A shell that once
# ran `export HATCHET_CLIENT_TOKEN=...` (e.g. pasted from `just hatchet-token`
# output) keeps shadowing every future `.env` edit/rotation in that session,
# silently — `just dev`/`just worker` boot fine, then fail deep inside a
# request with something like Hatchet's UNAUTHENTICATED, or Alembic pointing
# at the wrong database, because the process never saw the current secret.
#
# `source` this at the top of any recipe that talks to Postgres/Hatchet/
# RustFS/Redis or reads app Settings — it makes `.env` win unconditionally.
set -a
[ -f .env ] && . ./.env
[ -f .env.local ] && . ./.env.local
set +a
