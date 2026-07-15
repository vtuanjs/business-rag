# 0007 — Auth: refresh-token rotation & existence-hiding

## Context

Access tokens are short-lived; refresh tokens are long-lived and dangerous if leaked or replayed. Thread/file resources belong to users, but the LangGraph checkpointer and object store have no notion of ownership.

## Decision

**Token flow.** `POST /auth/login` returns a short-lived JWT access token in the body, plus a long-lived refresh token as an HttpOnly `Set-Cookie` scoped to `/auth` — never in a JSON body, so page JS can't read it. `POST /auth/refresh` exchanges the cookie for a new access token **and rotates** the refresh token in the same call: only the token's `jti` (not the token) is persisted, and `rotate()` updates that row in place, so a stale — already-rotated or revoked — `jti` never matches again and can't be replayed.

**Authorization.** `get_current_user` gates `/tutor/*` and `/files/*` (verification happens earlier in `JWTAuthMiddleware`); `get_current_admin` layers on for `/admin/*` (403 unless `User.type == ADMIN`). New registrations are always `USER`; an admin is **seeded** (`db/seed/`), never self-promoted.

**Existence-hiding.** `ChatThreadOwner` maps a `thread_id` to its owner. Requests for someone else's thread (or an unowned file key) return **404, not 403** — a 403 would confirm the resource exists.

## Consequences

- Passwords use argon2 (`passlib`, `security.py`, pure functions). The seed `CryptContext` also accepts bcrypt so seeds can hash inline with pgcrypto.
- `SECURE_COOKIES` must be `false` for local plain-http dev (browsers drop `Secure` cookies over HTTP).
- Deleting a thread must remove both the `ChatThreadOwner` row and the checkpointed history — the checkpointer won't cascade on its own.
