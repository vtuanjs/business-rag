"""RustFS/S3-compatible implementation of `storages.interface.ObjectStore`.
Depends on an injected `aioboto3.Session` — never constructs its own, so
callers (and tests) control the backend, same DI rule as
`storages.postgres.store`."""

import aioboto3

from storages.rustfs.session import open_client
from storages.rustfs.settings import get_rustfs_settings


class RustfsObjectStore:
    def __init__(self, session: aioboto3.Session, *, bucket: str | None = None) -> None:
        self._session = session
        self._bucket = bucket or get_rustfs_settings().bucket

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        async with open_client(self._session) as client:
            await client.put_object(
                Bucket=self._bucket, Key=key, Body=data, ContentType=content_type
            )

    async def get(self, key: str) -> tuple[bytes, str]:
        async with open_client(self._session) as client:
            response = await client.get_object(Bucket=self._bucket, Key=key)
            body = await response["Body"].read()
            content_type = response.get("ContentType", "application/octet-stream")
            return body, content_type

    async def delete(self, key: str) -> None:
        async with open_client(self._session) as client:
            await client.delete_object(Bucket=self._bucket, Key=key)
