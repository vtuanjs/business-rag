"""aioboto3 session + bucket bootstrap for RustFS. Mirrors
`storages.postgres.session`'s shape: a cached, cheap-to-hold long-lived
object (`aioboto3.Session` here, `AsyncEngine` there) with the actual
per-call client opened fresh each time — S3 clients are async context
managers, not connections worth pooling by hand."""

from functools import lru_cache
from typing import Any

import aioboto3

from storages.rustfs.settings import get_rustfs_settings


@lru_cache
def get_boto_session() -> aioboto3.Session:
    return aioboto3.Session()


def _client_kwargs() -> dict:
    settings = get_rustfs_settings()
    return {
        "endpoint_url": settings.endpoint_url,
        "aws_access_key_id": settings.access_key,
        "aws_secret_access_key": settings.secret_key,
        "region_name": settings.region,
    }


def open_client(session: aioboto3.Session) -> Any:
    """Returns an async-context-manager S3 client; callers must `async with` it."""
    return session.client("s3", **_client_kwargs())


async def ensure_bucket() -> None:
    """Create the configured bucket if it doesn't exist yet. Called once
    from `api/app.py`'s `lifespan`, mirroring the checkpointer's own
    `await checkpointer.setup()` startup call."""
    settings = get_rustfs_settings()
    async with open_client(get_boto_session()) as client:
        try:
            await client.head_bucket(Bucket=settings.bucket)
        except Exception:  # noqa: BLE001 — any failure means "assume missing, try to create"
            await client.create_bucket(Bucket=settings.bucket)
