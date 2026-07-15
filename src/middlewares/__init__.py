"""Starlette/FastAPI middleware, collected in one top-level package so
`api.app` (and any future app) can pull in cross-cutting HTTP
concerns without them living inside the API layer itself."""

from middlewares.jwt_auth import JWTAuthMiddleware
from middlewares.request_id import (
    RequestContextFilter,
    RequestIDMiddleware,
    request_id_var,
    thread_id_var,
    user_id_var,
)

__all__ = [
    "JWTAuthMiddleware",
    "RequestContextFilter",
    "RequestIDMiddleware",
    "request_id_var",
    "thread_id_var",
    "user_id_var",
]
