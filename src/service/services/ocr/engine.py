"""OCR engine: PaddleOCR runs in a dedicated child process.

This process (the one that owns the event loop) never imports paddleocr. Paddle holds the GIL
for the whole inference call, so running it in a thread would freeze the event loop with it
(measured: during an 8-second inference the main thread was blocked almost the entire time)
and every other endpoint in the process would stop responding. A child process has its own
GIL and stays out of the way.
"""

from __future__ import annotations

import multiprocessing
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, TypeVar

import numpy as np

from .paragraphs import TextBlock, make_block

T = TypeVar("T")


@dataclass(frozen=True)
class OcrPageData:
    """Raw recognition result of one page: page size plus text blocks."""

    page_index: int
    width: int
    height: int
    blocks: list[TextBlock]


class OcrEngine(Protocol):
    """What OcrExtractor needs from an engine; tests can substitute a fake."""

    def recognize_image(self, image: np.ndarray) -> list[OcrPageData]: ...

    def recognize_pdf(self, pdf_path: str) -> list[OcrPageData]: ...

    def close(self) -> None: ...


# ---- The functions below run in the child process ----

_predictor: Any = None


def _load_model(lang: str) -> None:
    """First task in the child process: load the models.

    If it fails, the exception is re-raised in the main process and application startup fails
    with it.
    """
    global _predictor
    from paddleocr import PaddleOCR

    # Disable document orientation classification, unwarping and text line orientation: saves
    # downloading and running 3 extra models, at the cost of not straightening rotated or
    # curved photos.
    _predictor = PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        engine="paddle",
    )


def _recognize_image(image: np.ndarray) -> list[OcrPageData]:
    """Recognize one image (a BGR array)."""
    return [_to_page(res) for res in _predictor.predict(image)]


def _recognize_pdf(pdf_path: str) -> list[OcrPageData]:
    """Recognize a PDF, one result per page.

    PaddleX dispatches on the file suffix, so the path must end with .pdf.
    """
    return [_to_page(res) for res in _predictor.predict(pdf_path)]


def _to_page(res: Mapping[str, Any]) -> OcrPageData:
    height, width = res["doc_preprocessor_res"]["output_img"].shape[:2]
    # Use rec_polys, not dt_polys: rec_texts[i] corresponds to rec_polys[i], while dt_polys
    # holds every detected box. The two diverge as soon as text_rec_score_thresh is raised.
    blocks = [
        make_block(text, float(score), poly)
        for text, score, poly in zip(
            res["rec_texts"], res["rec_scores"], res["rec_polys"], strict=True
        )
    ]
    page_index = res.get("page_index")
    return OcrPageData(
        page_index=0 if page_index is None else page_index,
        width=int(width),
        height=int(height),
        blocks=blocks,
    )


# ---- Everything below runs in the main process ----


class SingleWorkerProcess:
    """Runs functions in a dedicated child process, one task at a time.

    `setup` is the first task in the child process and the constructor waits for it, so the
    worker is ready once construction finishes. If the child process crashes (for example on a
    segfault in the inference engine), the next call rebuilds it.
    """

    def __init__(self, setup: Callable[[], None]) -> None:
        self._setup = setup
        self._lock = threading.Lock()
        self._pool = self._start_pool(setup)

    def run(self, fn: Callable[..., T], *args: Any) -> T:
        pool = self._pool
        try:
            return pool.submit(fn, *args).result()
        except BrokenProcessPool:
            # The child process crashed: rebuild it so later requests recover, but fail this
            # one without a retry (the crash was most likely caused by this very input, so a
            # retry would only crash again).
            self._restart(pool)
            raise

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _start_pool(self, setup: Callable[[], None]) -> ProcessPoolExecutor:
        # Always use spawn: the parent is multi-threaded, and a forked child may deadlock.
        pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        try:
            pool.submit(setup).result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # don't leave an orphaned process
            raise
        return pool

    def _restart(self, pool: ProcessPoolExecutor) -> None:
        with self._lock:  # when concurrent requests hit the same crash, rebuild only once
            if self._pool is pool:
                pool.shutdown(wait=False)
                self._pool = self._start_pool(self._setup)


class PaddleOcrEngine:
    """OcrEngine backed by PaddleOCR; inference runs serially in a child process."""

    def __init__(self, worker: SingleWorkerProcess) -> None:
        self._worker = worker

    @classmethod
    def create(cls, lang: str = "ch") -> PaddleOcrEngine:
        """Start the child process and load the models.

        Takes a few seconds, so it is only called at application startup.
        """
        return cls(SingleWorkerProcess(partial(_load_model, lang)))

    def recognize_image(self, image: np.ndarray) -> list[OcrPageData]:
        return self._worker.run(_recognize_image, image)

    def recognize_pdf(self, pdf_path: str) -> list[OcrPageData]:
        return self._worker.run(_recognize_pdf, pdf_path)

    def close(self) -> None:
        self._worker.shutdown()
