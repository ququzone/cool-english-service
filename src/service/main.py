"""Application entry point: builds the FastAPI app and wires the services together.

Adding a service:
1. implement router.py (the HTTP layer) and the business modules under
   src/cool_english/services/<name>/;
2. include its router in create_app(), and create and release its heavy resources (models
   and the like) in lifespan().
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool

from . import health
from .services.ocr.extractor import OcrExtractor
from .services.ocr.router import router as ocr_router
from .settings import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the heavy resources of each service (models and the like) and release them."""
    settings: Settings = app.state.settings
    async with AsyncExitStack() as stack:
        # Creating and closing both wait on the child process, so keep them off the event
        # loop.
        ocr_extractor = await run_in_threadpool(OcrExtractor.create, settings)
        stack.push_async_callback(run_in_threadpool, ocr_extractor.close)
        app.state.ocr_extractor = ocr_extractor
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="cool-english service", lifespan=lifespan)
    app.state.settings = settings or Settings()

    app.include_router(health.router)
    app.include_router(ocr_router, prefix="/api")
    return app


app = create_app()


def main() -> None:
    """Entry point of `uv run cool-english` (see [project.scripts])."""
    settings: Settings = app.state.settings
    uvicorn.run(app, host=settings.host, port=settings.port)
