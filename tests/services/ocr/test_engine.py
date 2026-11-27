"""Tests for SingleWorkerProcess.

No PaddleOCR involved: only process isolation and crash recovery.
"""

import os
from concurrent.futures.process import BrokenProcessPool

import pytest

from cool_english.services.ocr.engine import SingleWorkerProcess

_setup_pids: list[int] = []


def _setup() -> None:
    """First task in the child process: record the child's pid."""
    _setup_pids.append(os.getpid())


def _failing_setup() -> None:
    raise RuntimeError("model download failed")


def _info(crash: bool) -> tuple[int, int, int]:
    """Return (current child pid, pid recorded by setup, parent pid); crash the child if `crash`."""
    if crash:
        os._exit(1)
    return os.getpid(), _setup_pids[-1], os.getppid()


def test_tasks_run_in_a_separate_process_after_setup() -> None:
    worker = SingleWorkerProcess(_setup)
    try:
        child_pid, setup_pid, parent_pid = worker.run(_info, False)
    finally:
        worker.shutdown()
    assert child_pid == setup_pid
    assert parent_pid == os.getpid()
    assert child_pid != parent_pid


def test_worker_is_rebuilt_after_a_crash() -> None:
    worker = SingleWorkerProcess(_setup)
    try:
        first_pid, _, _ = worker.run(_info, False)
        with pytest.raises(BrokenProcessPool):
            worker.run(_info, True)
        second_pid, setup_pid, parent_pid = worker.run(_info, False)
    finally:
        worker.shutdown()
    assert second_pid != first_pid
    assert second_pid == setup_pid  # the new child process ran setup again
    assert parent_pid == os.getpid()


def test_setup_failure_propagates() -> None:
    with pytest.raises(RuntimeError, match="model download failed"):
        SingleWorkerProcess(_failing_setup)
