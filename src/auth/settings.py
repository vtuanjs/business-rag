"""Token-signing policy. Where the account data itself lives is
`storages.postgres.settings.StorageSettings` — kept separate so this package stays
usable (and extractable, like `ai_gateway`) independent of storage choice.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # HMAC secret for signing access and refresh tokens. REQUIRED — no default
    # on purpose: a fallback here would be publicly known (it'd be in this
    # file), so a server that forgot to set JWT_SECRET_KEY would silently sign
    # tokens with a guessable secret. Missing, empty, or shorter than 32 bytes
    # ⇒ pydantic raises at startup. The 32-byte floor is RFC 7518 §3.2's
    # minimum for HS256; PyJWT otherwise only emits an InsecureKeyLengthWarning,
    # which is precisely the kind of thing nobody reads in a server log.
    jwt_secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"

    # Access tokens are short-lived; `/auth/refresh` (backed by the
    # HttpOnly refresh-token cookie) mints a new one without re-login.
    # Configurable via env: JWT_ACCESS_TOKEN_EXPIRE_MINUTES.
    jwt_access_token_expire_minutes: int = 30

    # Refresh tokens are long-lived and rotated on every use (see
    # `auth.router.refresh`) — one live row per user in the `RefreshToken`
    # table, revoked wholesale on logout. Configurable via env:
    # JWT_REFRESH_TOKEN_EXPIRE_MINUTES.
    jwt_refresh_token_expire_minutes: int = 60 * 24 * 30

    # Name/attributes of the cookie carrying the refresh token. Scoped to
    # `/auth` so it's only ever sent to `/auth/refresh` and `/auth/logout`,
    # never to `/tutor/*` or the static web UI. `secure_cookies=False` is a
    # dev-only escape hatch for testing over plain HTTP — always true
    # outside a laptop, since `Secure` cookies are dropped over HTTP.
    refresh_cookie_name: str = "refresh_token"
    secure_cookies: bool = True


@lru_cache
def get_auth_settings() -> AuthSettings:
    return AuthSettings()
