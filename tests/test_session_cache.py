
"""Integration tests for Redis-backed session metadata."""

from datetime import timedelta

import pytest

from backend.redis_client import RedisClient
from backend.session_cache import SessionCache
from backend.state import SessionState, utc_now


@pytest.fixture(name="session_cache")
def session_cache_fixture():
    """Create a Redis-backed cache for an isolated test."""
    client = RedisClient()

    if not client.ping():
        client.close()
        pytest.fail("Redis connection is unavailable.")

    cache = SessionCache(client)

    yield cache

    client.close()


def test_save_and_get_session(session_cache):
    """Verify that a saved session can be restored."""
    session = SessionState.create()
    session.corpus_generation = "generation-after-replacement"

    try:
        session_cache.save_session(session)

        restored = session_cache.get_session(session.session_id)

        assert restored is not None
        assert restored.session_id == session.session_id
        assert restored.created_at == session.created_at
        assert restored.last_activity == session.last_activity
        assert restored.corpus_generation == "generation-after-replacement"

    finally:
        session_cache.delete_session(session.session_id)


def test_touch_session_updates_activity(session_cache):
    """Verify that touching a session updates its activity timestamp."""
    session = SessionState.create()
    session.corpus_generation = "generation-after-replacement"

    try:
        session_cache.save_session(session)
        previous_activity = session.last_activity

        # Simulate a stale in-memory session object.
        session.corpus_generation = "legacy"

        session_cache.touch_session(session)

        restored = session_cache.get_session(session.session_id)

        assert restored is not None
        assert restored.last_activity >= previous_activity
        assert restored.corpus_generation == "generation-after-replacement"

        # The touch operation must also synchronize the in-memory object.
        assert session.corpus_generation == "generation-after-replacement"

    finally:
        session_cache.delete_session(session.session_id)


def test_find_expired_sessions(session_cache):
    """Verify that inactive sessions are identified as expired."""
    session = SessionState.create()
    session.created_at = utc_now() - timedelta(minutes=32)
    session.last_activity = utc_now() - timedelta(minutes=31)

    try:
        session_cache.save_session(session)

        expired = session_cache.find_expired_sessions()
        expired_ids = {item.session_id for item in expired}

        assert session.session_id in expired_ids

    finally:
        session_cache.delete_session(session.session_id)


def test_delete_session(session_cache):
    """Verify that deleting a session removes its stored metadata."""
    session = SessionState.create()

    session_cache.save_session(session)

    assert session_cache.delete_session(session.session_id) is True
    assert session_cache.get_session(session.session_id) is None


def test_invalid_session_id_is_rejected(session_cache):
    """Verify that invalid session IDs raise a validation error."""
    with pytest.raises(ValueError, match="Invalid session ID"):
        session_cache.get_session("invalid-session-id")
