"""Response models of the OCR API."""

from pydantic import BaseModel, Field


class OcrLine(BaseModel):
    """One extracted line of text and its bounding rectangle."""

    text: str
    bbox: list[float] = Field(description="[x_min, y_min, x_max, y_max] in pixels")


class OcrPage(BaseModel):
    """Recognition and paragraph result of one page."""

    page_index: int
    width: int
    height: int
    raw_count: int = Field(
        description="Number of text blocks used to build the paragraphs; low-confidence blocks "
        "are already filtered out"
    )
    paragraphs: list[str]
    full_text: str = Field(description="Paragraphs separated by a blank line")
    lines: list[OcrLine]


class OcrExtractResponse(BaseModel):
    """An image counts as one page; a PDF yields one element per page."""

    pages: list[OcrPage]
