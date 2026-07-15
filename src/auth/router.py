"""Auth endpoints: register, login, token refresh/logout, and the caller's
own profile. Handlers depend on the `UserStore`/`RefreshTokenStore`
interfaces (via `Depends`), never a session/ORM directly — see
`storages.interface`.

The refresh token ships as an HttpOnly `Set-Cookie`, scoped to `/auth` (so
it's only ever sent back to `/auth/refresh`/`/auth/logout`, never
`/tutor/*`), never in a JSON body — the access token returned in the body
is the only thing readable by page JS."""

from datetime import datetime

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from auth.dependencies import get_current_user
from auth.schemas import LoginRequest, RegisterRequest, TokenResponse, UserPublic
from auth.security import (
    IssuedRefreshToken,
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)
from auth.settings import get_auth_settings
from pkg.utils import naive_utcnow
from storages import RefreshTokenStore, User, UserStore, get_refresh_token_store, get_user_store

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_refresh_cookie(response: Response, token: str, expires_at: datetime) -> None:
    settings = get_auth_settings()
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=token,
        expires=expires_at,
        httponly=True,
        secure=settings.secure_cookies,
        samesite="lax",
        path="/auth",
    )


def _clear_refresh_cookie(response: Response) -> None:
    settings = get_auth_settings()
    response.delete_cookie(
        key=settings.refresh_cookie_name,
        httponly=True,
        secure=settings.secure_cookies,
        samesite="lax",
        path="/auth",
    )


def _token_response(response: Response, user_id: int, issued: IssuedRefreshToken) -> TokenResponse:
    """Set the rotated refresh cookie and return the access-token body —
    shared by `login` (first issue) and `refresh` (rotation), which differ
    only in whether they `create` or `rotate` the stored row beforehand."""
    _set_refresh_cookie(response, issued.token, issued.expires_at)
    return TokenResponse(access_token=create_access_token(user_id))


async def _issue_token_pair(
    response: Response, user_id: int, refresh_token_store: RefreshTokenStore
) -> TokenResponse:
    issued = create_refresh_token(user_id)
    await refresh_token_store.create(
        user_id=user_id, jti=issued.jti, expires_at=issued.expires_at.replace(tzinfo=None)
    )
    return _token_response(response, user_id, issued)


@router.post("/register", response_model=UserPublic)
async def register(body: RegisterRequest, user_store: UserStore = Depends(get_user_store)) -> User:
    if await user_store.get_by_email(body.email) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="Email already registered")
    return await user_store.create(email=body.email, password=hash_password(body.password))


@router.post("/login", response_model=TokenResponse)
async def login(
    body: LoginRequest,
    response: Response,
    user_store: UserStore = Depends(get_user_store),
    refresh_token_store: RefreshTokenStore = Depends(get_refresh_token_store),
) -> TokenResponse:
    user = await user_store.get_by_email(body.email)
    if user is None or not verify_password(body.password, user.password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    return await _issue_token_pair(response, user.id, refresh_token_store)


@router.post("/refresh", response_model=TokenResponse)
async def refresh(
    request: Request,
    response: Response,
    user_store: UserStore = Depends(get_user_store),
    refresh_token_store: RefreshTokenStore = Depends(get_refresh_token_store),
) -> TokenResponse:
    """Exchanges the HttpOnly refresh-token cookie for a new access token,
    rotating the refresh token (and its cookie) in the same call — the old
    token's `jti` no longer matches any stored row once rotated, so it
    can't be replayed."""
    settings = get_auth_settings()
    raw_token = request.cookies.get(settings.refresh_cookie_name)
    if raw_token is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Missing refresh token")
    try:
        claims = decode_refresh_token(raw_token)
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token") from exc

    stored = await refresh_token_store.get_by_jti(claims.jti)
    now = naive_utcnow()
    if stored is None or stored.revoked_at is not None or stored.expires_at < now:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    user = await user_store.get_by_id(claims.user_id)
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    issued = create_refresh_token(user.id)
    await refresh_token_store.rotate(
        stored, jti=issued.jti, expires_at=issued.expires_at.replace(tzinfo=None)
    )
    return _token_response(response, user.id, issued)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    response: Response,
    refresh_token_store: RefreshTokenStore = Depends(get_refresh_token_store),
) -> None:
    """Best-effort: revokes the stored refresh token if the cookie is
    present and valid, and always clears the cookie regardless."""
    settings = get_auth_settings()
    raw_token = request.cookies.get(settings.refresh_cookie_name)
    if raw_token is not None:
        try:
            claims = decode_refresh_token(raw_token)
        except jwt.PyJWTError:
            claims = None
        if claims is not None:
            stored = await refresh_token_store.get_by_jti(claims.jti)
            if stored is not None:
                await refresh_token_store.revoke(stored)
    _clear_refresh_cookie(response)


@router.get("/me", response_model=UserPublic)
async def me(current_user: User = Depends(get_current_user)) -> User:
    return current_user
