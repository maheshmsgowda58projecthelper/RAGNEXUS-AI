
"""Tests for Redis-backed session management."""

# The duplicate-code checker reports similarities between independent
# production modules and test fixtures while checking this test module.
# Keep these tests independent rather than coupling them to production code.
# pylint: disable=duplicate-code

import json
from unittest.mock import MagicMock

import pytest

from backend.session_manager import SessionManager
from backend.state import SessionState


@pytest.fixture(name="session_cache")
def session_cache_fixture():
    """Provide a mocked Redis-backed session cache."""
    return MagicMock()


@pytest.fixture(name="manager")
def manager_fixture(tmp_path, session_cache):
    """Create a session manager using isolated temporary storage."""
    return SessionManager(
        storage_dir=str(tmp_path),
        session_cache=session_cache,
    )


def test_create_session_saves_to_redis_and_local_copy(manager, session_cache):
    """Save a newly created session to Redis and local storage."""
    session = manager.create_session()

    session_cache.save_session.assert_called_once_with(session)

    local_file = manager.storage_dir / f"{session.session_id}.json"
    assert local_file.exists()

    saved = json.loads(local_file.read_text(encoding="utf-8"))
    assert saved["session_id"] == session.session_id


def test_get_session_reads_redis_first(manager, session_cache):
    """Retrieve a session from Redis before using local storage."""
    session = SessionState.create()
    session_cache.get_session.return_value = session

    restored = manager.get_session(session.session_id)

    assert restored == session
    session_cache.get_session.assert_called_once_with(session.session_id)


def test_missing_redis_session_is_not_restored_from_local_copy(
    manager,
    session_cache,
):
    """Do not restore a local session when Redis has no matching record."""
    session = manager.create_session()
    session_cache.get_session.return_value = None

    restored = manager.get_session(session.session_id)

    assert restored is None


def test_touch_session_updates_redis_and_local_copy(manager, session_cache):
    """Update session activity and persist the updated session."""
    session = SessionState.create()
    session_cache.get_session.return_value = session

    previous_activity = session.last_activity
    updated = manager.touch_session(session.session_id)

    assert updated.last_activity >= previous_activity
    session_cache.save_session.assert_called_once_with(updated)


def test_find_expired_sessions_uses_redis_index(manager, session_cache):
    """Retrieve expired sessions from the Redis expiry index."""
    expired = SessionState.create()
    session_cache.find_expired_sessions.return_value = [expired]

    result = manager.find_expired_sessions()

    assert result == [expired]
    session_cache.find_expired_sessions.assert_called_once_with(None)


def test_delete_session_removes_redis_and_local_copy(manager, session_cache):
    """Delete a session from Redis and remove its local copy."""
    session = manager.create_session()
    session_cache.delete_session.return_value = True

    result = manager.delete_session_record(session.session_id)

    assert result is True
    session_cache.delete_session.assert_called_once_with(session.session_id)

    local_file = manager.storage_dir / f"{session.session_id}.json"
    assert not local_file.exists()


def test_touch_missing_session_raises_key_error(manager, session_cache):
    """Raise an error when updating a session that does not exist."""
    session_cache.get_session.return_value = None

    with pytest.raises(KeyError, match="Session not found"):
        manager.touch_session("12345678-1234-5678-1234-567812345678")


def test_invalid_session_id_is_rejected(manager):
    """Reject malformed session IDs."""
    with pytest.raises(ValueError, match="Invalid session ID"):
        manager.get_session("invalid-session-id")
