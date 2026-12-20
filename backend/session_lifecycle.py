"""Anonymous session lifecycle operations.

A browser refresh cannot be detected reliably from a server-side unload event.
The frontend must retain the previous session ID in Streamlit session state and
pass it here when it creates a replacement session. TTL cleanup remains the
fallback for browser crashes and lost connections.
"""

import logging

from backend.config import get_settings
from backend.state import SessionState

logger = logging.getLogger(__name__)


class SessionLifecycle:
    """Coordinate session creation, refresh, activity and explicit ending."""

    def __init__(self, session_manager, cleanup_queue) -> None:
        """Initialize lifecycle operations with session and cleanup services."""
        self.session_manager = session_manager
        self.cleanup_queue = cleanup_queue
        self.ttl_minutes = get_settings().session_ttl_minutes

    def create_session(self, previous_session_id: str | None = None) -> SessionState:
        """Create a fresh session and enqueue cleanup of its predecessor.

        The new session is created first so a cleanup-queue outage cannot leave
        the user without an active session. If enqueueing fails, the existing
        inactivity/TTL cleanup remains the fallback for the predecessor.
        """
        new_session = self.session_manager.create_session()

        if previous_session_id and previous_session_id != new_session.session_id:
            try:
                self.schedule_cleanup(previous_session_id, "browser-refresh")
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception(
                    "Could not enqueue cleanup for previous session %s; "
                    "TTL cleanup will remain the fallback.",
                    previous_session_id,
                )

        return new_session

    def schedule_cleanup(
        self,
        session_id: str,
        reason: str,
        delay_seconds: int = 0,
    ) -> str:
        """Queue cleanup for an existing session after validating its ID."""
        # Validate existence and ID before queueing work.
        session = self.session_manager.get_session(session_id)
        if session is None:
            logger.info("No active session to schedule: %s", session_id)
            return ""
        return self.cleanup_queue.enqueue(
            session_id=session_id,
            reason=reason,
            delay_seconds=delay_seconds,
        )

    def touch(self, session_id: str) -> SessionState:
        """Update session activity or schedule cleanup when it has expired."""
        session = self.session_manager.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        if session.is_expired(self.ttl_minutes):
            self.schedule_cleanup(session_id, "inactivity-timeout")
            raise TimeoutError("Session expired; create a new session.")
        return self.session_manager.touch_session(session_id)

    def end_session(self, session_id: str) -> str:
        """Schedule immediate cleanup after an explicit session-ending request."""
        return self.schedule_cleanup(session_id, "explicit-end-session")

    def begin_cleanup(self, job: dict) -> bool:
        """Atomically claim a cleanup job before destructive resource deletion.

        For inactivity jobs, the Redis registry compares the last-activity
        timestamp observed by this worker with the current record. A concurrent
        touch wins or the cleanup claim wins; they cannot both succeed.
        Explicit end and browser-refresh jobs intentionally fence the session
        regardless of its activity timestamp.
        """
        if not isinstance(job, dict):
            raise TypeError("Cleanup job must be a dictionary.")

        session_id = job.get("session_id")
        if not session_id:
            raise ValueError("Cleanup job is missing its session ID.")

        reason = job.get("reason", "session-ended")
        session = self.session_manager.get_session(session_id)
        if session is None:
            # Orphaned resources may remain even after the registry expires.
            return True

        if reason == "inactivity-timeout":
            if not session.is_expired(self.ttl_minutes):
                return False
            claimed = self.session_manager.mark_cleanup(
                session_id,
                reason,
                expected_last_activity=session.last_activity,
            )
        else:
            claimed = self.session_manager.mark_cleanup(
                session_id,
                reason,
            )

        # None means the registry vanished between read and claim; allow
        # idempotent orphan cleanup. False means a concurrent touch won.
        return claimed is not False

    def should_process_cleanup(self, job: dict) -> bool:
        """Revalidate inactivity jobs immediately before deleting resources.

        Explicit end-session and browser-refresh jobs are intentional cleanup
        requests and are not cancelled by this inactivity check. If an
        inactivity job was queued but the session has since been touched,
        return False so the worker can discard the stale job.

        A missing registry record is allowed through: cleanup is idempotent
        and may still need to remove orphaned FAISS/Neo4j/cache data.
        """
        if not isinstance(job, dict):
            raise TypeError("Cleanup job must be a dictionary.")

        reason = job.get("reason")
        if reason != "inactivity-timeout":
            return True

        session_id = job.get("session_id")
        if not session_id:
            raise ValueError("Cleanup job is missing its session ID.")

        session = self.session_manager.get_session(session_id)
        if session is None:
            return True

        if session.is_expired(self.ttl_minutes):
            return True

        logger.info(
            "Skipping stale inactivity cleanup for active session %s",
            session_id,
        )
        return False

    def schedule_expired_sessions(self) -> int:
        """Find expired sessions and enqueue inactivity cleanup jobs."""
        expired = self.session_manager.find_expired_sessions()
        queued = 0
        for session in expired:
            if self.cleanup_queue.enqueue(
                session.session_id, reason="inactivity-timeout"
            ):
                queued += 1
        return queued
