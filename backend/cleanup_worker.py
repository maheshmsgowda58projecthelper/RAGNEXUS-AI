
"""Background worker for Redis cleanup jobs and expired sessions."""

import logging
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

from backend.cleanup import SessionCleanup
from backend.config import get_settings
from backend.session_lifecycle import SessionLifecycle

logger = logging.getLogger(__name__)


@dataclass
class _WorkerState:
    """Manage thread synchronization and lifecycle state."""

    stop_event: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    thread: Thread | None = None
    closed: bool = False


class CleanupWorker:
    """Process queued cleanup jobs and schedule TTL-expired sessions."""

    def __init__(
        self,
        cleanup_service: SessionCleanup | None = None,
        cleanup_queue=None,
        session_lifecycle: SessionLifecycle | None = None,
        interval_seconds: int | None = None,
    ) -> None:
        """Initialize the worker and its cleanup dependencies."""
        settings = get_settings()

        self._owns_cleanup_service = cleanup_service is None
        self.cleanup_service = (
            cleanup_service
            if cleanup_service is not None
            else SessionCleanup()
        )
        self.cleanup_queue = cleanup_queue
        self.session_lifecycle = session_lifecycle
        self.interval_seconds = (
            settings.cleanup_interval_seconds
            if interval_seconds is None
            else interval_seconds
        )
        self._state = _WorkerState()

        if (
            isinstance(self.interval_seconds, bool)
            or not isinstance(self.interval_seconds, int)
            or self.interval_seconds < 1
        ):
            raise ValueError("Cleanup interval must be a positive integer.")

    def start(self) -> None:
        """Start the background cleanup thread if it is not running."""
        with self._state.lock:
            if self._state.closed:
                raise RuntimeError("Cleanup worker has been stopped.")

            if self._state.thread and self._state.thread.is_alive():
                return

            self._state.stop_event.clear()
            self._state.thread = Thread(
                target=self._run,
                name="session-cleanup-worker",
                daemon=True,
            )
            self._state.thread.start()

    def _should_process_job(self, job: dict) -> bool:
        """Atomically claim a session before deleting its resources."""
        if self.session_lifecycle is not None:
            return self.session_lifecycle.begin_cleanup(job)

        prepare_cleanup = getattr(
            self.cleanup_service,
            "prepare_cleanup",
            None,
        )

        if callable(prepare_cleanup):
            return prepare_cleanup(
                job["session_id"],
                job.get("reason", "session-ended"),
            )

        # Backward compatibility for injected legacy services.
        return True

    def _complete_job(self, job: dict) -> None:
        """Complete a claimed job and report unsuccessful completion."""
        completed = self.cleanup_queue.complete(
            job["job_id"],
            job["claim_token"],
        )

        if not completed:
            logger.warning(
                "Could not complete cleanup job %s: "
                "claim may have expired or changed.",
                job["job_id"],
            )

    def _retry_job(self, job: dict) -> None:
        """Return a failed job to the queue for another attempt."""
        try:
            self.cleanup_queue.retry(job)
        except Exception:  # pylint: disable=broad-exception-caught
            # The processing lease allows another worker to recover it.
            logger.exception(
                "Could not retry cleanup job %s. "
                "Its processing lease will allow recovery.",
                job["job_id"],
            )

    def _process_job(self, job: dict) -> None:
        """Process one claimed cleanup job."""
        job_id = job["job_id"]
        session_id = job["session_id"]

        try:
            if not self._should_process_job(job):
                self._complete_job(job)
                return

            if self.cleanup_service.cleanup_session(session_id):
                self._complete_job(job)
            else:
                self._retry_job(job)

        except Exception:  # pylint: disable=broad-exception-caught
            # Keep the worker alive and return failed jobs to the queue.
            logger.exception(
                "Processing cleanup job %s failed.",
                job_id,
            )
            self._retry_job(job)

    def _process_queue(self) -> None:
        """Claim and process a bounded batch of queued cleanup jobs."""
        if self.cleanup_queue is None:
            return

        # Bound each pass so a busy queue does not starve the worker.
        for _ in range(50):
            job = self.cleanup_queue.claim_due()

            if job is None:
                break

            if not job.get("claim_token"):
                logger.error(
                    "Cleanup job %s has no claim token.",
                    job["job_id"],
                )
                continue

            self._process_job(job)

    def _run_cleanup_pass(self) -> None:
        """Run the configured cleanup strategy once."""
        if self.cleanup_queue is None:
            self.cleanup_service.cleanup_expired_sessions()
            return

        if self.session_lifecycle is not None:
            self.session_lifecycle.schedule_expired_sessions()

        # Queued jobs are the sole cleanup path when configured.
        self._process_queue()

    def _run(self) -> None:
        """Run periodic cleanup passes until the worker is stopped."""
        while not self._state.stop_event.is_set():
            try:
                self._run_cleanup_pass()
            except Exception:  # pylint: disable=broad-exception-caught
                # A failed pass must not terminate the periodic worker.
                logger.exception("Scheduled cleanup pass failed.")

            self._state.stop_event.wait(self.interval_seconds)

    def stop(self) -> None:
        """Stop the worker and close its owned cleanup service."""
        with self._state.lock:
            if self._state.closed:
                return

            self._state.closed = True
            self._state.stop_event.set()
            thread = self._state.thread

        if thread and thread.is_alive():
            thread.join(timeout=10)

        if thread and thread.is_alive():
            logger.error(
                "Cleanup worker did not stop within 10 seconds."
            )
            return

        if self._owns_cleanup_service:
            self.cleanup_service.close()

    def __enter__(self):
        """Start the worker when entering a context manager."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Stop the worker when leaving a context manager."""
        self.stop()
