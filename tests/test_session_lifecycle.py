"""Tests for anonymous session lifecycle operations."""

from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from backend.session_lifecycle import SessionLifecycle
from backend.state import SessionState, utc_now


@pytest.fixture(name="dependencies")
def dependency_context():
    """Provide mocked dependencies for session lifecycle tests."""
    manager = MagicMock()
    queue = MagicMock()

    lifecycle = SessionLifecycle(manager, queue)

    return lifecycle, manager, queue


def test_create_session_without_previous_session(dependencies):
    """Create a session without scheduling cleanup."""
    lifecycle, manager, queue = dependencies
    new_session = SessionState.create()
    manager.create_session.return_value = new_session

    result = lifecycle.create_session()

    assert result == new_session
    manager.create_session.assert_called_once()
    queue.enqueue.assert_not_called()


def test_browser_refresh_schedules_old_session_cleanup(dependencies):
    """Create a new session and schedule cleanup of the previous one."""
    lifecycle, manager, queue = dependencies

    old_session = SessionState.create()
    new_session = SessionState.create()

    manager.get_session.return_value = old_session
    manager.create_session.return_value = new_session
    queue.enqueue.return_value = "cleanup-job-1"

    result = lifecycle.create_session(old_session.session_id)

    assert result == new_session
    queue.enqueue.assert_called_once_with(
        session_id=old_session.session_id,
        reason="browser-refresh",
        delay_seconds=0,
    )


def test_explicit_end_session_schedules_cleanup(dependencies):
    """Schedule immediate cleanup when a session explicitly ends."""
    lifecycle, manager, queue = dependencies

    session = SessionState.create()
    manager.get_session.return_value = session
    queue.enqueue.return_value = "cleanup-job-2"

    result = lifecycle.end_session(session.session_id)

    assert result == "cleanup-job-2"
    queue.enqueue.assert_called_once_with(
        session_id=session.session_id,
        reason="explicit-end-session",
        delay_seconds=0,
    )


def test_touch_active_session_updates_activity(dependencies):
    """Update activity for an active session without scheduling cleanup."""
    lifecycle, manager, queue = dependencies

    session = SessionState.create()
    manager.get_session.return_value = session
    manager.touch_session.return_value = session

    result = lifecycle.touch(session.session_id)

    assert result == session
    manager.touch_session.assert_called_once_with(session.session_id)
    queue.enqueue.assert_not_called()


def test_touch_expired_session_schedules_cleanup(dependencies):
    """Schedule cleanup and reject activity for an expired session."""
    lifecycle, manager, queue = dependencies

    session = SessionState.create()
    session.last_activity = utc_now() - timedelta(minutes=31)
    manager.get_session.return_value = session

    with pytest.raises(TimeoutError, match="Session expired"):
        lifecycle.touch(session.session_id)

    queue.enqueue.assert_called_once_with(
        session_id=session.session_id,
        reason="inactivity-timeout",
        delay_seconds=0,
    )
    manager.touch_session.assert_not_called()


def test_schedule_cleanup_for_missing_session(dependencies):
    """Avoid scheduling cleanup when the session does not exist."""
    lifecycle, manager, queue = dependencies
    manager.get_session.return_value = None

    result = lifecycle.schedule_cleanup(
        "12345678-1234-5678-1234-567812345678",
        "browser-refresh",
    )

    assert result == ""
    queue.enqueue.assert_not_called()


def test_schedule_expired_sessions(dependencies):
    """Schedule cleanup for every session returned as expired."""
    lifecycle, manager, queue = dependencies

    session_one = SessionState.create()
    session_two = SessionState.create()

    manager.find_expired_sessions.return_value = [
        session_one,
        session_two,
    ]
    queue.enqueue.side_effect = ["job-1", "job-2"]

    result = lifecycle.schedule_expired_sessions()

    assert result == 2
    assert queue.enqueue.call_count == 2
