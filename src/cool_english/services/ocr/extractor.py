"""OCR business logic: takes file bytes (an image or a PDF) and returns paragraphs by page.

Independent of HTTP, so routers, scripts and tests can all call it directly.
"""

from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import pypdfium2

from ...settings import Settings
from .engine import OcrEngine, OcrPageData, PaddleOcrEngine
from .paragraphs import extract_paragraphs
from .schemas import OcrExtractResponse, OcrLine, OcrPage

_PDF_MAGIC = b"%PDF-"
_BAD_IMAGE_MESSAGE = "Cannot decode the image; supported formats are JPG, PNG, BMP, WebP, TIFF"


class OcrInputError(ValueError):
    """The input file cannot be processed (corrupt image, too many PDF pages, ...)."""


class OcrExtractor:
    def __init__(
        self,
        engine: OcrEngine,
        *,
        min_confidence: float,
        max_upload_bytes: int,
        max_pages: int,
        max_image_pixels: int,
    ) -> None:
        self._engine = engine
        self._min_confidence = min_confidence
        self.max_upload_bytes = max_upload_bytes  # the router uses it to cap the upload size
        self._max_pages = max_pages
        self._max_image_pixels = max_image_pixels

    @classmethod
    def create(cls, settings: Settings) -> OcrExtractor:
        """Load the models and create the instance.

        Importing paddleocr and loading the models take several seconds, so this is only
        called at application startup.
        """
        engine = PaddleOcrEngine.create(lang=settings.ocr_lang)
        return cls(
            engine,
            min_confidence=settings.ocr_min_confidence,
            max_upload_bytes=settings.ocr_max_upload_mb * 1024 * 1024,
            max_pages=settings.ocr_max_pages,
            max_image_pixels=settings.ocr_max_image_pixels,
        )

    def extract(self, data: bytes, min_confidence: float | None = None) -> OcrExtractResponse:
        """Recognize an image or a PDF; `min_confidence` falls back to the service setting."""
        if min_confidence is None:
            min_confidence = self._min_confidence
        pages = (
            self._recognize_pdf(data)
            if data.startswith(_PDF_MAGIC)
            else self._recognize_image(data)
        )
        return OcrExtractResponse(pages=[_to_page(page, min_confidence) for page in pages])

    def close(self) -> None:
        self._engine.close()

    def _recognize_image(self, data: bytes) -> list[OcrPageData]:
        # Decode with the same decoder PaddleX uses internally (OpenCV, BGR), so the result
        # matches what passing a file path directly would give.
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise OcrInputError(_BAD_IMAGE_MESSAGE) from exc
        if image is None:
            raise OcrInputError(_BAD_IMAGE_MESSAGE)
        height, width = image.shape[:2]
        if width * height > self._max_image_pixels:
            raise OcrInputError(
                f"Image is {width}x{height} pixels, which exceeds the limit of "
                f"{self._max_image_pixels}"
            )
        return self._engine.recognize_image(image)

    def _recognize_pdf(self, data: bytes) -> list[OcrPageData]:
        # PaddleX tells input types apart by file suffix, so a PDF has to be written to a
        # .pdf file first.
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        try:
            with tmp:
                tmp.write(data)
            page_count = self._count_pages(tmp.name)
            if page_count > self._max_pages:
                raise OcrInputError(
                    f"PDF has {page_count} pages, which exceeds the limit of {self._max_pages}"
                )
            return self._engine.recognize_pdf(tmp.name)
        finally:
            os.unlink(tmp.name)

    @staticmethod
    def _count_pages(path: str) -> int:
        try:
            with pypdfium2.PdfDocument(path) as doc:
                return len(doc)
        except pypdfium2.PdfiumError as exc:
            raise OcrInputError("Cannot parse the PDF file") from exc


def _to_page(page: OcrPageData, min_confidence: float) -> OcrPage:
    result = extract_paragraphs(page.blocks, min_confidence)
    return OcrPage(
        page_index=page.page_index,
        width=page.width,
        height=page.height,
        raw_count=result.raw_count,
        paragraphs=result.paragraphs,
        full_text=result.full_text,
        lines=[
            OcrLine(text=line.text, bbox=[line.x_min, line.y_min, line.x_max, line.y_max])
            for line in result.lines
        ],
    )
