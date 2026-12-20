
"""Tests for session cleanup operations."""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.cleanup import SessionCleanup


def create_cleanup():
    """Create a cleanup service with mocked dependencies."""
    manager = MagicMock()
    vectors = MagicMock()
    graph = MagicMock()

    manager.get_session.return_value = SimpleNamespace(
        session_id="test-session"
    )
    manager.delete_session_record.return_value = True

    cleanup = SessionCleanup(
        session_manager=manager,
        vector_store=vectors,
        graph_store=graph,
    )

    return cleanup, manager, vectors, graph


def create_keyword_cleanup():
    """Create cleanup with an injected keyword store."""
    cleanup, manager, vectors, graph = create_cleanup()
    keyword = MagicMock()
    cleanup.keyword_store = keyword

    return cleanup, manager, vectors, graph, keyword


def test_cleanup_deletes_all_session_data():
    """Delete vector, graph, and session registry data."""
    cleanup, manager, vectors, graph = create_cleanup()

    result = cleanup.cleanup_session("test-session")

    assert result is True
    vectors.delete_session.assert_called_once_with("test-session")
    graph.delete_session.assert_called_once_with("test-session")
    manager.delete_session_record.assert_called_once_with("test-session")


def test_cleanup_removes_orphaned_resources_when_session_is_missing():
    """Remove session resources even when its registry record is missing."""
    cleanup, manager, vectors, graph = create_cleanup()
    manager.get_session.return_value = None

    result = cleanup.cleanup_session("missing-session")

    assert result is True
    vectors.delete_session.assert_called_once_with("missing-session")
    graph.delete_session.assert_called_once_with("missing-session")
    manager.delete_session_record.assert_called_once_with("missing-session")


def test_cleanup_preserves_registry_when_graph_cleanup_fails():
    """Preserve the registry record when graph cleanup fails."""
    cleanup, manager, vectors, graph = create_cleanup()
    graph.delete_session.side_effect = RuntimeError("Neo4j unavailable")

    result = cleanup.cleanup_session("test-session")

    assert result is False
    vectors.delete_session.assert_called_once_with("test-session")
    manager.delete_session_record.assert_not_called()


def test_cleanup_expired_sessions():
    """Clean expired sessions and report cleanup counts."""
    cleanup, manager, vectors, graph = create_cleanup()

    expired_session = SimpleNamespace(session_id="test-session")
    manager.find_expired_sessions.return_value = [expired_session]

    result = cleanup.cleanup_expired_sessions()

    assert result == {
        "expired_found": 1,
        "cleaned": 1,
        "failed": 0,
    }

    vectors.delete_session.assert_called_once_with("test-session")
    graph.delete_session.assert_called_once_with("test-session")


def test_cleanup_deletes_keyword_index_for_session():
    """Delete keyword records belonging to the requested session."""
    cleanup, manager, vectors, graph, keyword = create_keyword_cleanup()

    result = cleanup.cleanup_session("test-session")

    assert result is True
    vectors.delete_session.assert_called_once_with("test-session")
    graph.delete_session.assert_called_once_with("test-session")
    keyword.delete_session.assert_called_once_with("test-session")
    manager.delete_session_record.assert_called_once_with("test-session")


def test_cleanup_preserves_registry_when_keyword_cleanup_fails():
    """Preserve the registry when SQLite keyword cleanup fails."""
    cleanup, manager, _, _, keyword = create_keyword_cleanup()
    keyword.delete_session.side_effect = sqlite3.OperationalError(
        "SQLite unavailable"
    )

    result = cleanup.cleanup_session("test-session")

    assert result is False
    keyword.delete_session.assert_called_once_with("test-session")
    manager.delete_session_record.assert_not_called()
