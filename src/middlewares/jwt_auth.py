"""Verifies the bearer JWT on protected routes before they run, rejecting a
missing/invalid/expired token with 401 up front. Token *decoding* is a pure,
persistence-free operation (`auth.security.decode_access_token`), so it fits
here without pulling storage access into the middleware layer — loading the
actual `User` row still happens downstream in `auth.dependencies.get_current_user`,
which trusts the user id this middleware already verified.
"""

import jwt
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from auth.security import decode_access_token

# Path prefixes that require a valid bearer token. `/auth/register` and
# `/auth/login` (bearer token doesn't exist yet) and `/health` (polled by the
# health badge) stay public; everything else this app serves (static web UI)
# is untouched since it never matches these prefixes. `/files` covers the
# generic uploaded-file endpoints (`api.platform`); `/chat` the RAG chat
# endpoints (`api.app`); `/documents`/`/ingestion-jobs` the document
# ingestion endpoints (`api.documents`); `/admin` the admin API
# (`api.admin`, further gated to ADMINs by `auth.get_current_admin`).
_PROTECTED_PREFIXES = ("/chat", "/documents", "/ingestion-jobs", "/files", "/auth/me", "/admin")

_UNAUTHORIZED_BODY = {"detail": "Not authenticated"}
_UNAUTHORIZED_HEADERS = {"WWW-Authenticate": "Bearer"}


class JWTAuthMiddleware(BaseHTTPMiddleware):
    """Decodes and verifies the `Authorization: Bearer <token>` header for
    protected paths, stamping the verified user id onto `request.state.user_id`
    so downstream dependencies don't need to decode the token a second time."""

    def __init__(
        self, app: ASGIApp, protected_prefixes: tuple[str, ...] = _PROTECTED_PREFIXES
    ) -> None:
        super().__init__(app)
        self._protected_prefixes = protected_prefixes

    async def dispatch(self, request: Request, call_next) -> Response:
        if not request.url.path.startswith(self._protected_prefixes):
            return await call_next(request)

        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            return JSONResponse(_UNAUTHORIZED_BODY, status_code=401, headers=_UNAUTHORIZED_HEADERS)
        try:
            request.state.user_id = decode_access_token(token)
        except jwt.PyJWTError:
            return JSONResponse(_UNAUTHORIZED_BODY, status_code=401, headers=_UNAUTHORIZED_HEADERS)
        return await call_next(request)
