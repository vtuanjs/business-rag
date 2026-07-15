"""RustFS-backed implementation of `storages.interface.ObjectStore` — the
sibling package to `storages.postgres`, following the same "one package per
backend" split. Everything RustFS/S3-specific (the client session, bucket
settings, the concrete store class) lives here so a different object-store
backend would be a sibling package next to this one, never touching
`storages.interface`."""

from storages.rustfs.session import ensure_bucket, get_boto_session
from storages.rustfs.settings import RustfsSettings, get_rustfs_settings
from storages.rustfs.store import RustfsObjectStore

__all__ = [
    "RustfsObjectStore",
    "RustfsSettings",
    "ensure_bucket",
    "get_boto_session",
    "get_rustfs_settings",
]
