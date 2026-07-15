"""Request/response bodies for the auth API — plain Pydantic, not the
SQLModel table classes, so the DB schema is free to grow fields (e.g. a
future `is_verified`) without changing the wire contract."""

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from storages import UserType


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserPublic(BaseModel):
    id: int
    email: str
    type: UserType
    created_at: datetime
