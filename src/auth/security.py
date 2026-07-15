"""Password hashing and access/refresh-token signing/verification. Pure
functions — no storage access, so this module has no dependency to inject.
Refresh-token *persistence* (tracking and rotating the live `jti` so a
presented token can be checked for revocation) lives in
`storages.postgres.store.PostgresRefreshTokenStore`, wired through
`auth.router`."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from passlib.context import CryptContext

from auth.settings import get_auth_settings
from pkg.utils import uuid7

# argon2 is the default for hash_password (first scheme wins); bcrypt is
# accepted too since db/seed/*.sql hashes with pgcrypto's crypt(), which
# can't produce argon2.
_pwd_context = CryptContext(schemes=["argon2", "bcrypt"], deprecated="auto")

_ACCESS_KIND = "access"
_REFRESH_KIND = "refresh"


def hash_password(password: str) -> str:
    return _pwd_context.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return _pwd_context.verify(password, hashed_password)


def create_access_token(user_id: int) -> str:
    settings = get_auth_settings()
    expires_at = datetime.now(UTC) + timedelta(minutes=settings.jwt_access_token_expire_minutes)
    payload = {"sub": str(user_id), "exp": expires_at, "kind": _ACCESS_KIND}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> int:
    """Returns the user id encoded in `token`. Raises `jwt.PyJWTError` on any
    invalid/expired/malformed token — callers translate that to a 401."""
    settings = get_auth_settings()
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    return int(payload["sub"])


@dataclass(frozen=True)
class IssuedRefreshToken:
    token: str
    jti: str
    expires_at: datetime


def create_refresh_token(user_id: int) -> IssuedRefreshToken:
    """Signs a new refresh token with a fresh `jti`. The `jti` — not the
    token itself — is what gets persisted, so a presented token can be
    checked for revocation/rotation without storing the raw token value."""
    settings = get_auth_settings()
    jti = uuid7()
    expires_at = datetime.now(UTC) + timedelta(minutes=settings.jwt_refresh_token_expire_minutes)
    payload = {"sub": str(user_id), "exp": expires_at, "kind": _REFRESH_KIND, "jti": jti}
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return IssuedRefreshToken(token=token, jti=jti, expires_at=expires_at)


@dataclass(frozen=True)
class RefreshTokenClaims:
    user_id: int
    jti: str


def decode_refresh_token(token: str) -> RefreshTokenClaims:
    """Returns the claims encoded in a refresh `token`. Raises
    `jwt.PyJWTError` on any invalid/expired/malformed token, or if it's a
    valid access token presented where a refresh token is required —
    callers translate both into a 401."""
    settings = get_auth_settings()
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    if payload.get("kind") != _REFRESH_KIND:
        raise jwt.InvalidTokenError("not a refresh token")
    return RefreshTokenClaims(user_id=int(payload["sub"]), jti=payload["jti"])
