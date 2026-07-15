"""FastAPI dependency for protected routes: load the user identified by
`middlewares.jwt_auth.JWTAuthMiddleware` (via `request.state.user_id`)
through the injected `UserStore` — never a concrete session/ORM call, so this
module has no idea what's backing storage. Token verification itself already
happened in that middleware, which runs ahead of routing and 401s before this
dependency is ever reached for an invalid/missing token."""

from fastapi import Depends, HTTPException, Request, status

from storages import User, UserStore, UserType, get_user_store

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)

_FORBIDDEN = HTTPException(
    status_code=status.HTTP_403_FORBIDDEN,
    detail="Admin access required",
)


async def get_current_user(
    request: Request,
    user_store: UserStore = Depends(get_user_store),
) -> User:
    user_id = getattr(request.state, "user_id", None)
    if user_id is None:
        raise _UNAUTHORIZED
    user = await user_store.get_by_id(user_id)
    if user is None or not user.is_active:
        raise _UNAUTHORIZED
    return user


async def get_current_admin(current_user: User = Depends(get_current_user)) -> User:
    """Admin-only gate for `/admin` routes: builds on `get_current_user` (so
    authentication still runs first) and 403s unless the account is an
    `ADMIN`. 403, not 404 — the route existing isn't a secret, only the data
    behind it is."""
    if current_user.type != UserType.ADMIN:
        raise _FORBIDDEN
    return current_user
