"""Thin wrapper over Docling's `DocumentConverter` — parses a source file
(PDF, DOCX, HTML, ...) into a structured `ParsedDocument`. OCR uses
`RapidOcrOptions` (bundled ONNX weights, no network/system-binary dependency)
rather than Docling's default `OcrAutoOptions` — deliberate offline-
friendliness."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from observability.otel import observe
from storages.postgres.models import SpanKind


@dataclass
class ParseOptions:
    ocr_enabled: bool = True
    generate_page_images: bool = True
    generate_picture_images: bool = True
    images_scale: float = 2.0
    table_mode_accurate: bool = True


@dataclass
class ParsedDocument:
    _docling_result: Any
    _markdown: str = field(default="", repr=False)

    def markdown(self) -> str:
        if not self._markdown:
            self._markdown = self._docling_result.document.export_to_markdown()
        return self._markdown

    @property
    def tables(self) -> list[Any]:
        return list(self._docling_result.document.tables)

    @property
    def page_count(self) -> int:
        return len(self._docling_result.document.pages)

    def iter_figures(self) -> Iterator[tuple[int, tuple[float, float, float, float], Any]]:
        """Yields (page_no, bbox, PictureItem) for every figure Docling
        extracted."""
        for item, _level in self._docling_result.document.iterate_items():
            if type(item).__name__ != "PictureItem":
                continue
            prov = item.prov[0] if item.prov else None
            page_no = prov.page_no if prov else 1
            bbox = (
                (prov.bbox.l, prov.bbox.t, prov.bbox.r, prov.bbox.b)
                if prov is not None
                else (0.0, 0.0, 0.0, 0.0)
            )
            yield page_no, bbox, item

    def page_image(self, page_no: int) -> bytes | None:
        page = self._docling_result.document.pages.get(page_no)
        if page is None or page.image is None:
            return None
        import io

        buf = io.BytesIO()
        page.image.pil_image.save(buf, format="PNG")
        return buf.getvalue()


@observe("ingestion.parse", kind=SpanKind.FLOW_METHOD)
def parse_document(path: str | Path, options: ParseOptions | None = None) -> ParsedDocument:
    """Parses `path` via Docling. Deferred import — `docling` is a core
    dependency, but keeping the import here matches this codebase's
    "heavy model-loading libraries imported at point of use" convention and
    keeps `ingestion.parse` importable in environments that haven't run
    `uv sync` yet (e.g. this package's own unit tests, which inject a fake
    parser)."""
    options = options or ParseOptions()
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    ocr_options = RapidOcrOptions() if options.ocr_enabled else None
    pipeline_options = PdfPipelineOptions(
        do_ocr=options.ocr_enabled,
        ocr_options=ocr_options,
        generate_page_images=options.generate_page_images,
        generate_picture_images=options.generate_picture_images,
        images_scale=options.images_scale,
    )
    if options.table_mode_accurate:
        pipeline_options.table_structure_options.mode = "accurate"
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    result = converter.convert(str(path))
    return ParsedDocument(_docling_result=result)
