"""Where uploaded-image bytes live. RustFS (https://github.com/rustfs/rustfs)
is an S3-compatible, self-hosted object store — settings mirror what any
S3-compatible client needs, kept separate from `storages.postgres.settings`
since the two backends are configured independently."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RustfsSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        env_prefix="RUSTFS_",
        extra="ignore",
    )

    # S3 API endpoint + credentials. REQUIRED — no defaults on purpose: a
    # localhost/rustfsadmin fallback would let a server that forgot these
    # start up writing uploads nowhere (or with dev credentials) instead of
    # failing loudly. RUSTFS_ENDPOINT_URL=http://host:9000
    endpoint_url: str = Field(min_length=1)
    access_key: str = Field(min_length=1)
    secret_key: str = Field(min_length=1)
    bucket: str = "business-rag-uploads"
    # RustFS ignores this, but boto3's S3 client requires some region string.
    region: str = "us-east-1"


@lru_cache
def get_rustfs_settings() -> RustfsSettings:
    return RustfsSettings()
