# cool-english service

The backend of cool-english: several services assembled in one FastAPI application. For now there is only OCR.

## Project layout

```
src/service/
├── main.py          Application entry point: create_app() assembles all services, lifespan() loads and releases heavy resources
├── settings.py      Configuration (environment variables with the prefix SERVICE_)
├── health.py        GET /health
└── services/        Each subdirectory is one service
    └── ocr/
        ├── router.py      HTTP layer: POST /api/ocr/extract
        ├── extractor.py   Business layer: file bytes → paragraphs grouped by page
        ├── engine.py      PaddleOCR engine; inference runs in a child process
        ├── paragraphs.py  Text blocks → lines → paragraphs (pure functions)
        └── schemas.py     Response models
tests/
├── services/ocr/     Fast tests that need no model
└── paddle/           Slow tests that need the real PaddleOCR models
```

## Development

You need [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version`.

```bash
uv sync                                    # Install dependencies (Paddle is large, so the first run is slow)
uv run cool-english                        # Start the server, at http://127.0.0.1:8000 by default
uv run uvicorn service.main:app --reload   # Hot reload while developing
```

The OCR models are loaded at startup (about 4 seconds). The interactive API documentation is served at `/docs`.

## API

### `POST /api/ocr/extract`

Upload an image or a PDF and get the text back as paragraphs grouped by page.

```bash
curl -F "file=@page.jpg" "http://127.0.0.1:8000/api/ocr/extract?min_confidence=0.6"
```

| Parameter | Location | Description |
| --- | --- | --- |
| `file` | form | An image (JPG, PNG, BMP, WebP, TIFF) or a PDF |
| `min_confidence` | query, optional | Confidence threshold for text blocks, from 0 to 1. Defaults to the `SERVICE_OCR_MIN_CONFIDENCE` setting |

An image counts as one page, and a PDF yields one element per page:

```json
{
  "pages": [
    {
      "page_index": 0,
      "width": 1169,
      "height": 1223,
      "raw_count": 14,
      "paragraphs": ["Yaming went to Mount Huangshan with his family.", "..."],
      "full_text": "Yaming went to Mount Huangshan with his family.\n\n...",
      "lines": [{"text": "Yaming went to Mount Huangshan with", "bbox": [180.0, 38.0, 1111.0, 99.0]}]
    }
  ]
}
```

| Status code | Meaning |
| --- | --- |
| 413 | The file exceeds the size limit |
| 422 | The image cannot be decoded, the PDF cannot be parsed, the page limit is exceeded, or a parameter is invalid |
| 503 | OCR is not initialized (the application did not go through its normal startup) |
| 500 | Inference failed. When the OCR child process crashes, the request gets a 500 and the child process is rebuilt afterwards |

## Configuration

The service is configured through environment variables, which can also be written to a `.env` file:

| Variable | Default | Description |
| --- | --- | --- |
| `SERVICE_HOST` / `SERVICE_PORT` | `127.0.0.1` / `8000` | Listen address. Set the host to `0.0.0.0` when deploying in a container |
| `SERVICE_OCR_LANG` | `ch` | Language parameter of PaddleOCR |
| `SERVICE_OCR_MIN_CONFIDENCE` | `0.5` | Confidence threshold for text blocks |
| `SERVICE_OCR_MAX_UPLOAD_MB` | `20` | Maximum upload size |
| `SERVICE_OCR_MAX_PAGES` | `10` | Maximum number of pages in a PDF. OCR runs one job at a time, so this keeps a large PDF from blocking the requests behind it |
| `SERVICE_OCR_MAX_IMAGE_PIXELS` | `50000000` | Maximum total number of pixels in an image |

## Tests

```bash
uv run pytest -m "not real_model"   # Fast tests, no model needed, done in about a second
uv run pytest -m real_model         # Real models, about 40 seconds; the models are downloaded on the first run
uv run ruff check src tests
```

## Adding a service

1. Implement `router.py` (the HTTP layer) and the business modules under `src/service/services/<name>/`.
2. Include its router in `create_app()` in `main.py`, and create and release its heavy resources in `lifespan()`.

## Design notes

- **OCR inference runs in a child process.** Paddle holds the GIL for the whole inference call, so running it in a thread
  would freeze the event loop with it and every other endpoint in the process would stop responding.
  A child process has its own GIL, and after a crash it is rebuilt automatically on the next request.
  The cost is that a startup script has to keep its entry point inside `if __name__ == "__main__":` (a requirement of
  spawn); the `uv run cool-english` and `uvicorn` commands both meet it.
- **Paragraph assembly is a pure function** (`paragraphs.py`) that does not depend on PaddleOCR, so it can be unit tested
  directly. The algorithm is a set of heuristics for single-column layouts: lines are grouped by vertical position, and
  paragraphs are split on indentation and vertical gaps. A multi-column layout gets merged into one.
- `paddleocr` is imported only in the OCR child process, so the main process and the other services do not pay for its
  import time.
