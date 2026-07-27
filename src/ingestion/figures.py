"""Crops each Docling `PictureItem`, uploads it to the `ObjectStore` (same
key scheme as `/files` uploads), captions it via a vision-capable model, and
embeds the caption so a figure can be retrieved by its own relevance
alongside text chunks. Links each figure onto the nearest chunk by page
proximity. Caption/embed failures degrade per-figure (the row still gets
written, `caption`/`embedding` left `None`) — never abort the whole
document, unlike a text-chunk embedding failure."""

import io
import logging
from dataclasses import dataclass

from pydantic import BaseModel

from ai_gateway import AIGateway
from ai_gateway.embeddings import embed_text
from ai_gateway.multimodal import image_content_block
from ingestion.artifacts import ArtifactCache, figure_content_key
from ingestion.chunk import ChunkRecord
from ingestion.parse import ParsedDocument
from modules.base import BaseModule, ModuleConfig
from observability.otel import observe
from pkg.utils import uuid7
from prompts.loader import load_prompt
from settings import get_settings
from storages.interface import ChunkArtifactStore, ObjectStore
from storages.postgres.models import ChunkArtifactKind, Figure, SpanKind
from task_type import TaskType

logger = logging.getLogger(__name__)

DEFAULT_FIGURE_CAPTION_PROMPT = load_prompt("figure_caption").prompt


class _CaptionInput(BaseModel):
    image_url: str


class _CaptionOutput(BaseModel):
    caption: str


class _CaptionModule(BaseModule[_CaptionInput, _CaptionOutput]):
    output_schema = _CaptionOutput

    def render_input(self, data: _CaptionInput) -> list[dict]:
        return [
            {"type": "text", "text": "Caption this image."},
            {"type": "image_url", "image_url": {"url": data.image_url}},
        ]


@dataclass
class _Crop:
    """One cropped+uploaded figure awaiting a caption. Holds the PNG bytes
    because they're both the caption model's input and the cache key's
    source — re-reading them from the object store to caption would be a
    round-trip for something already in hand."""

    page_no: int
    bbox: tuple[float, float, float, float]
    object_key: str
    png: bytes


def _nearest_chunk(page_no: int, chunks: list[ChunkRecord]) -> ChunkRecord | None:
    on_page = [c for c in chunks if c.page_no == page_no]
    if on_page:
        return on_page[0]
    with_page = [c for c in chunks if c.page_no is not None]
    if not with_page:
        return None
    return min(with_page, key=lambda c: abs((c.page_no or 0) - page_no))


@observe("ingestion.figures", kind=SpanKind.FLOW_METHOD)
async def extract_figures(
    parsed: ParsedDocument,
    chunks: list[ChunkRecord],
    *,
    document_id: str,
    document_file_id: str | None = None,
    object_store: ObjectStore,
    gateway: AIGateway | None = None,
    artifact_store: ChunkArtifactStore | None = None,
) -> list[Figure]:
    """Cropping/uploading and captioning are two passes rather than one loop,
    so every crop's cache key is known before the first caption call and the
    lookup can be a single query (ADR 0023). Captions are vision calls — the
    priciest per-unit work in this pipeline — so re-captioning unchanged
    figures is the most expensive possible way to change nothing."""
    settings = get_settings()
    caption_module = _CaptionModule(
        ModuleConfig(
            model_chain=settings.model_chain_for(TaskType.CAPTION),
            system_prompt=DEFAULT_FIGURE_CAPTION_PROMPT,
            max_tokens=settings.task_max_tokens.get(TaskType.CAPTION),
        ),
        gateway=gateway,
    )

    crops: list[_Crop] = []
    for page_no, bbox, item in parsed.iter_figures():
        try:
            pil_image = item.get_image(parsed._docling_result.document)
            if pil_image is None:
                continue
            buf = io.BytesIO()
            pil_image.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        except Exception as exc:  # noqa: BLE001 — skip this figure, keep ingesting the doc
            logger.warning("figure crop failed on page %s: %s", page_no, exc)
            continue

        object_key = f"{uuid7()}.png"
        try:
            await object_store.put(object_key, png_bytes, content_type="image/png")
        except Exception as exc:  # noqa: BLE001 — no key to caption/link without a successful upload
            logger.warning("figure upload failed on page %s: %s", page_no, exc)
            continue

        nearest = _nearest_chunk(page_no, chunks)
        if nearest is not None:
            nearest.figure_key = object_key
        crops.append(_Crop(page_no=page_no, bbox=bbox, object_key=object_key, png=png_bytes))

    cache = ArtifactCache(
        artifact_store, kind=ChunkArtifactKind.CAPTION, prompt=DEFAULT_FIGURE_CAPTION_PROMPT
    )
    keys = [cache.key(figure_content_key(crop.png)) for crop in crops]
    cached = await cache.load(keys)

    figures: list[Figure] = []
    for crop, key in zip(crops, keys):
        caption: str | None = (cached.get(key) or {}).get("caption")
        embedding: list[float] | None = None
        try:
            if caption is None:
                data_url = image_content_block(crop.png, "image/png")["image_url"]["url"]
                caption = (await caption_module.run(_CaptionInput(image_url=data_url))).caption
                cache.stage(key, {"caption": caption})
            embedding = await embed_text(
                caption, model=settings.rag_embedding_model, is_query=False
            )
        except Exception as exc:  # noqa: BLE001 — figure row still written, just uncaptioned
            logger.warning("figure caption/embed failed for %s: %s", crop.object_key, exc)

        figures.append(
            Figure(
                document_id=document_id,
                document_file_id=document_file_id,
                page_no=crop.page_no,
                object_key=crop.object_key,
                caption=caption,
                embedding=embedding,
                bbox={"l": crop.bbox[0], "t": crop.bbox[1], "r": crop.bbox[2], "b": crop.bbox[3]},
            )
        )
    await cache.flush()
    return figures
