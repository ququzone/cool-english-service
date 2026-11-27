"""Tests of the OCR API with a fake engine standing in for PaddleOCR, so no model is needed.

The TestClient is not used as a context manager, so the lifespan never runs and the real
model is never loaded.
"""

from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from cool_english.main import create_app
from cool_english.services.ocr.engine import OcrEngine, OcrPageData
from cool_english.services.ocr.extractor import OcrExtractor
from cool_english.services.ocr.paragraphs import TextBlock, make_block

URL = "/api/ocr/extract"


class FakeEngine:
    """Fake OcrEngine: records every call and returns preset results."""

    def __init__(self, *pages: OcrPageData) -> None:
        self.pages = list(pages)
        self.calls: list[dict[str, Any]] = []

    def recognize_image(self, image: np.ndarray) -> list[OcrPageData]:
        self.calls.append({"kind": "image", "shape": image.shape})
        return self.pages

    def recognize_pdf(self, pdf_path: str) -> list[OcrPageData]:
        path = Path(pdf_path)
        self.calls.append({"kind": "pdf", "path": str(path), "content": path.read_bytes()})
        return self.pages

    def close(self) -> None:
        self.calls.append({"kind": "close"})


def page(
    *blocks: TextBlock, page_index: int = 0, width: int = 100, height: int = 50
) -> OcrPageData:
    return OcrPageData(page_index=page_index, width=width, height=height, blocks=list(blocks))


def box(
    text: str, x_min: float, y_min: float, x_max: float, y_max: float, score: float = 0.99
) -> TextBlock:
    return make_block(text, score, [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]])


def make_extractor(engine: OcrEngine, **limits: int) -> OcrExtractor:
    limits = {
        "max_upload_bytes": 1024 * 1024,
        "max_pages": 10,
        "max_image_pixels": 10_000,
        **limits,
    }
    return OcrExtractor(engine, min_confidence=0.5, **limits)


def make_client(extractor: OcrExtractor | None = None) -> TestClient:
    app = create_app()
    if extractor is not None:
        app.state.ocr_extractor = extractor
    return TestClient(app)


def png_bytes(width: int = 30, height: int = 20, noise: bool = False) -> bytes:
    rng = np.random.default_rng(0)
    image = (
        rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        if noise
        else np.zeros((height, width, 3), np.uint8)
    )
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def pdf_bytes(pages: int = 1) -> bytes:
    images = [Image.new("RGB", (40, 20), "white") for _ in range(pages)]
    buffer = BytesIO()
    images[0].save(buffer, "PDF", save_all=True, append_images=images[1:])
    return buffer.getvalue()


def upload(client: TestClient, content: bytes, filename: str = "file.png", **params: float):
    return client.post(URL, files={"file": (filename, content)}, params=params)


def test_health() -> None:
    assert make_client().get("/health").json() == {"status": "ok"}


def test_extract_image_returns_paragraphs() -> None:
    engine = FakeEngine(page(box("Hello", 0, 0, 50, 20), box("world", 60, 1, 110, 19)))
    response = upload(make_client(make_extractor(engine)), png_bytes())
    assert response.status_code == 200
    result = response.json()["pages"][0]
    assert result["page_index"] == 0
    assert (result["width"], result["height"]) == (100, 50)
    assert result["paragraphs"] == ["Hello world"]
    assert result["full_text"] == "Hello world"
    assert result["raw_count"] == 2
    assert result["lines"] == [{"text": "Hello world", "bbox": [0.0, 0.0, 110.0, 20.0]}]
    assert engine.calls == [{"kind": "image", "shape": (20, 30, 3)}]


def test_extract_pdf_uses_temp_file_that_is_removed_afterwards() -> None:
    content = pdf_bytes(pages=2)
    engine = FakeEngine(page(page_index=0), page(page_index=1))
    response = upload(make_client(make_extractor(engine)), content, filename="doc.pdf")
    assert response.status_code == 200
    assert [p["page_index"] for p in response.json()["pages"]] == [0, 1]
    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert call["kind"] == "pdf"
    assert call["content"] == content
    assert call["path"].endswith(".pdf")
    assert not Path(call["path"]).exists()


def test_corrupt_image_is_rejected() -> None:
    response = upload(make_client(make_extractor(FakeEngine())), b"not an image at all")
    assert response.status_code == 422
    assert "Cannot decode" in response.json()["detail"]


def test_corrupt_pdf_is_rejected() -> None:
    response = upload(
        make_client(make_extractor(FakeEngine())), b"%PDF-1.4 not really a pdf", "doc.pdf"
    )
    assert response.status_code == 422
    assert "Cannot parse" in response.json()["detail"]


def test_oversized_upload_is_rejected() -> None:
    engine = FakeEngine()
    response = upload(
        make_client(make_extractor(engine, max_upload_bytes=100)), png_bytes(50, 50, noise=True)
    )
    assert response.status_code == 413
    assert engine.calls == []


def test_too_many_pages_are_rejected() -> None:
    engine = FakeEngine()
    response = upload(
        make_client(make_extractor(engine, max_pages=1)), pdf_bytes(pages=2), "doc.pdf"
    )
    assert response.status_code == 422
    assert "2 pages" in response.json()["detail"]
    assert engine.calls == []


def test_oversized_image_is_rejected() -> None:
    engine = FakeEngine()
    response = upload(make_client(make_extractor(engine, max_image_pixels=100)), png_bytes())
    assert response.status_code == 422
    assert engine.calls == []


def test_min_confidence_defaults_to_service_setting() -> None:
    engine = FakeEngine(
        page(box("Keep", 0, 0, 50, 20, score=0.6), box("Drop", 60, 1, 110, 19, score=0.4))
    )
    response = upload(make_client(make_extractor(engine)), png_bytes())
    assert response.json()["pages"][0]["full_text"] == "Keep"


def test_min_confidence_query_overrides_setting() -> None:
    engine = FakeEngine(
        page(box("Keep", 0, 0, 50, 20, score=0.9), box("Drop", 60, 1, 110, 19, score=0.6))
    )
    response = upload(make_client(make_extractor(engine)), png_bytes(), min_confidence=0.8)
    assert response.json()["pages"][0]["full_text"] == "Keep"


def test_min_confidence_must_be_a_ratio() -> None:
    response = upload(make_client(make_extractor(FakeEngine())), png_bytes(), min_confidence=1.5)
    assert response.status_code == 422


def test_missing_file_is_rejected() -> None:
    assert make_client(make_extractor(FakeEngine())).post(URL).status_code == 422


def test_ocr_is_unavailable_before_startup() -> None:
    assert upload(make_client(), png_bytes()).status_code == 503
