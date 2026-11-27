"""Runs the whole API against the real PaddleOCR models.

Slow (about 40 seconds); the models are downloaded on first run.
To run only the fast tests: uv run pytest -m "not real_model"
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cool_english.main import create_app
from cool_english.settings import Settings

pytestmark = pytest.mark.real_model

IMAGE = Path(__file__).parent / "data" / "1.jpg"
URL = "/api/ocr/extract"

EXPECTED_PARAGRAPHS = [
    "Yaming went to Mount Huangshan with his family.",
    "The landscape there was amazing. Yaming saw the Guest-Greeting Pine, the Sea of Clouds, "
    "lots of strange rocks, and many ancient buildings.",
    "Emma went back to the US with her mum and sister.",
    "She went to a strawberry festival near her grandparents' house in Seattle.",
    "At the festival, she ate some strawberry cookies and chocolates.",
    "She stayed with her grandparents for ten days.",
]


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app(Settings(ocr_min_confidence=0.6))
    with TestClient(app) as client:  # entering the context manager runs the lifespan
        yield client


def test_extract_full_text_from_image(client: TestClient) -> None:
    with IMAGE.open("rb") as f:
        response = client.post(URL, files={"file": ("1.jpg", f, "image/jpeg")})

    assert response.status_code == 200
    assert "paddleocr" not in sys.modules  # inference runs in a child process
    page = response.json()["pages"][0]
    assert page["page_index"] == 0
    assert (page["width"], page["height"]) == (1169, 1223)
    assert page["raw_count"] == 14
    assert len(page["lines"]) == 14
    assert page["paragraphs"] == EXPECTED_PARAGRAPHS
    assert page["full_text"] == "\n\n".join(EXPECTED_PARAGRAPHS)


def test_extract_pdf(client: TestClient, tmp_path: Path) -> None:
    pdf_path = tmp_path / "one.pdf"
    Image.open(IMAGE).convert("RGB").save(pdf_path, "PDF")
    with pdf_path.open("rb") as f:
        response = client.post(URL, files={"file": ("one.pdf", f, "application/pdf")})

    assert response.status_code == 200
    pages = response.json()["pages"]
    assert [p["page_index"] for p in pages] == [0]
    assert "Mount Huangshan" in pages[0]["full_text"]
