
"""Tests for the background cleanup worker."""

from unittest.mock import MagicMock

import pytest

from backend.cleanup_worker import CleanupWorker


@pytest.fixture(name="cleanup_service")
def cleanup_service_fixture():
    """Provide a mocked cleanup service."""
    return MagicMock()


@pytest.fixture(name="cleanup_queue")
def cleanup_queue_fixture():
    """Provide a mocked Redis cleanup queue."""
    return MagicMock()


@pytest.fixture(name="worker")
def cleanup_worker_fixture(cleanup_service, cleanup_queue):
    """Create a cleanup worker with mocked dependencies."""
    return CleanupWorker(
        cleanup_service=cleanup_service,
        cleanup_queue=cleanup_queue,
        interval_seconds=1,
    )


def make_job():
    """Create a representative claimed cleanup job."""
    return {
        "job_id": "job-123",
        "session_id": "12345678-1234-5678-1234-567812345678",
        "claim_token": "claim-token-123",
        "attempts": 0,
    }


def test_worker_completes_successful_cleanup(
    worker,
    cleanup_service,
    cleanup_queue,
):
    """Complete a job when session cleanup succeeds."""
    job = make_job()

    cleanup_queue.claim_due.side_effect = [job, None]
    cleanup_service.cleanup_session.return_value = True
    cleanup_queue.complete.return_value = True

    getattr(worker, "_process_queue")()

    cleanup_service.cleanup_session.assert_called_once_with(
        job["session_id"]
    )
    cleanup_queue.complete.assert_called_once_with(
        job["job_id"],
        job["claim_token"],
    )
    cleanup_queue.retry.assert_not_called()


def test_worker_retries_failed_cleanup(
    worker,
    cleanup_service,
    cleanup_queue,
):
    """Retry a job when session cleanup returns false."""
    job = make_job()

    cleanup_queue.claim_due.side_effect = [job, None]
    cleanup_service.cleanup_session.return_value = False

    getattr(worker, "_process_queue")()

    cleanup_queue.retry.assert_called_once_with(job)
    cleanup_queue.complete.assert_not_called()


def test_worker_retries_when_cleanup_raises_exception(
    worker,
    cleanup_service,
    cleanup_queue,
):
    """Retry a job when session cleanup raises an exception."""
    job = make_job()

    cleanup_queue.claim_due.side_effect = [job, None]
    cleanup_service.cleanup_session.side_effect = RuntimeError(
        "Simulated cleanup failure"
    )

    getattr(worker, "_process_queue")()

    cleanup_queue.retry.assert_called_once_with(job)
    cleanup_queue.complete.assert_not_called()


def test_worker_handles_failed_completion(
    worker,
    cleanup_service,
    cleanup_queue,
):
    """Handle unsuccessful job completion without retrying it."""
    job = make_job()

    cleanup_queue.claim_due.side_effect = [job, None]
    cleanup_service.cleanup_session.return_value = True
    cleanup_queue.complete.return_value = False

    getattr(worker, "_process_queue")()

    cleanup_queue.complete.assert_called_once_with(
        job["job_id"],
        job["claim_token"],
    )


def test_worker_rejects_invalid_interval(cleanup_service):
    """Reject zero as an invalid cleanup interval."""
    with pytest.raises(ValueError, match="positive integer"):
        CleanupWorker(
            cleanup_service=cleanup_service,
            interval_seconds=0,
        )


def test_worker_rejects_boolean_interval(cleanup_service):
    """Reject boolean values as cleanup intervals."""
    with pytest.raises(ValueError, match="positive integer"):
        CleanupWorker(
            cleanup_service=cleanup_service,
            interval_seconds=True,
        )
