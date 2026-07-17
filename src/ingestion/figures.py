"""Crops each Docling `PictureItem`, uploads it to the `ObjectStore` (same
key scheme as `/files` uploads), captions it via a vision-capable model, and
embeds the caption so a figure can be retrieved by its own relevance
alongside text chunks. Links each figure onto the nearest chunk by page
proximity. Caption/embed failures degrade per-figure (the row still gets
written, `caption`/`embedding` left `None`) — never abort the whole
document, unlike a text-chunk embedding failure."""

import io
import logging

from pydantic import BaseModel

from ai_gateway import AIGateway
from ai_gateway.embeddings import embed_text
from ai_gateway.multimodal import image_content_block
from ingestion.chunk import ChunkRecord
from ingestion.parse import ParsedDocument
from modules.base import BaseModule, ModuleConfig
from observability.otel import observe
from pkg.utils import uuid7
from prompts.loader import load_prompt
from settings import get_settings
from storages.interface import ObjectStore
from storages.postgres.models import Figure, SpanKind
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
) -> list[Figure]:
    settings = get_settings()
    caption_module = _CaptionModule(
        ModuleConfig(
            model_chain=settings.model_chain_for(TaskType.CAPTION),
            system_prompt=DEFAULT_FIGURE_CAPTION_PROMPT,
            max_tokens=settings.task_max_tokens.get(TaskType.CAPTION),
        ),
        gateway=gateway,
    )
    figures: list[Figure] = []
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

        caption: str | None = None
        embedding: list[float] | None = None
        try:
            data_url = image_content_block(png_bytes, "image/png")["image_url"]["url"]
            result = await caption_module.run(_CaptionInput(image_url=data_url))
            caption = result.caption
            embedding = await embed_text(
                caption, model_chain=settings.rag_embedding_model_chain, is_query=False
            )
        except Exception as exc:  # noqa: BLE001 — figure row still written, just uncaptioned
            logger.warning("figure caption/embed failed for %s: %s", object_key, exc)

        nearest = _nearest_chunk(page_no, chunks)
        if nearest is not None:
            nearest.figure_key = object_key

        figures.append(
            Figure(
                document_id=document_id,
                document_file_id=document_file_id,
                page_no=page_no,
                object_key=object_key,
                caption=caption,
                embedding=embedding,
                bbox={"l": bbox[0], "t": bbox[1], "r": bbox[2], "b": bbox[3]},
            )
        )
    return figures
