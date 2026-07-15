"""Settings for the generic (non-tutor-specific) part of the `api` gateway
(`api.platform`), kept separate from `settings.TutorSettings` so
these routes stay reusable by any future feature module without pulling in
tutor policy."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class UploadSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Content types POST /files will accept for an uploaded image.
    # Configurable via env, e.g.
    # ALLOWED_IMAGE_CONTENT_TYPES='["image/png", "image/heic"]'.
    allowed_image_content_types: frozenset[str] = frozenset(
        {"image/png", "image/jpeg", "image/webp", "image/gif"}
    )

    # Max accepted size (bytes) for an image posted to POST /files.
    # Configurable via env: MAX_UPLOAD_BYTES.
    max_upload_bytes: int = 8 * 1024 * 1024


@lru_cache
def get_upload_settings() -> UploadSettings:
    return UploadSettings()
