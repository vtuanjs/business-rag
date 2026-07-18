"""Settings for the generic (non-tutor-specific) part of the `api` gateway
(`api.platform`), kept separate from `settings.RagSettings` so
these routes stay reusable by any future feature module without pulling in
tutor policy."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class UploadSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Content types POST /files will accept for an uploaded image (chat/
    # figure attachments). Configurable via env, e.g.
    # ALLOWED_IMAGE_CONTENT_TYPES='["image/png", "image/heic"]'.
    allowed_image_content_types: frozenset[str] = frozenset(
        {"image/png", "image/jpeg", "image/webp", "image/gif"}
    )

    # Content types POST /files will additionally accept for a document
    # later registered via POST /documents (ingestion). Configurable via
    # env, e.g. ALLOWED_DOCUMENT_CONTENT_TYPES='["application/pdf"]'.
    allowed_document_content_types: frozenset[str] = frozenset(
        {
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "text/html",
            "text/markdown",
            "text/plain",
        }
    )

    # Max accepted size (bytes) for a file posted to POST /files.
    # Configurable via env: MAX_UPLOAD_BYTES.
    max_upload_bytes: int = 32 * 1024 * 1024


@lru_cache
def get_upload_settings() -> UploadSettings:
    return UploadSettings()


# Maps each allowed content type to the file extension `POST /files` stores
# it under. Deriving this from `content_type.split("/")[-1]` breaks for any
# subtype with dots/pluses (the OOXML docx/pptx types) or whose subtype name
# isn't itself a real extension (`text/markdown` -> `.markdown`, which
# Docling's format sniffing doesn't recognize; `text/plain` -> `.plain`).
CONTENT_TYPE_EXTENSIONS: dict[str, str] = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "text/html": "html",
    "text/markdown": "md",
    "text/plain": "txt",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}
