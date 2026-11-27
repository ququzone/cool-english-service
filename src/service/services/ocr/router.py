from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool

from .extractor import OcrExtractor, OcrInputError
from .schemas import OcrExtractResponse

router = APIRouter(prefix="/ocr", tags=["ocr"])


def get_ocr_extractor(request: Request) -> OcrExtractor:
    """The OCR instance is created at startup and stored on app.state; tests can replace it."""
    extractor: OcrExtractor | None = getattr(request.app.state, "ocr_extractor", None)
    if extractor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "OCR service is not ready")
    return extractor


@router.post(
    "/extract",
    response_model=OcrExtractResponse,
    summary="Recognize an image or a PDF and return paragraphs grouped by page",
)
async def extract(
    file: Annotated[UploadFile, File(description="An image or a PDF file")],
    ocr: Annotated[OcrExtractor, Depends(get_ocr_extractor)],
    min_confidence: Annotated[
        float | None,
        Query(
            ge=0.0,
            le=1.0,
            description="Confidence threshold for text blocks; falls back to the service setting",
        ),
    ] = None,
) -> OcrExtractResponse:
    # Read one byte past the limit to detect an oversized upload without loading it all
    # into memory.
    max_bytes = ocr.max_upload_bytes
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File exceeds the size limit of {max_bytes // (1024 * 1024)} MB",
        )
    try:
        # extract blocks while it waits for the OCR child process, so run it in the
        # threadpool to keep the event loop free (the OCR itself does not run in this
        # process, see engine.py).
        return await run_in_threadpool(ocr.extract, data, min_confidence)
    except OcrInputError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
