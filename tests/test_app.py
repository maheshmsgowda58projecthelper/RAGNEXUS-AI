
"""Tests for the main Streamlit application's session handling."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

import app
from backend.corpus_coordinator import CorpusCoordinator
from backend.state import SessionState


@pytest.fixture(name="session_dependencies")
def session_dependency_context(monkeypatch):
    """Provide isolated Streamlit state and mocked session services."""

    session_state = {}

    monkeypatch.setattr(
        app,
        "st",
        SimpleNamespace(session_state=session_state),
    )

    lifecycle = MagicMock()
    manager = MagicMock()

    return session_state, lifecycle, manager


def test_create_new_session_returns_uuid_string(session_dependencies):
    """Create a session and return its UUID as a string."""
    session_state, lifecycle, manager = session_dependencies

    new_session = SessionState.create()
    lifecycle.create_session.return_value = new_session

    result = app.get_or_create_session(lifecycle, manager)

    assert result == new_session.session_id
    assert isinstance(result, str)
    assert session_state["session_id"] == new_session.session_id

    lifecycle.create_session.assert_called_once_with(
        previous_session_id=None
    )
    manager.get_session.assert_not_called()


def test_existing_session_is_reused(session_dependencies):
    """Reuse an existing valid session instead of creating another."""
    session_state, lifecycle, manager = session_dependencies

    session = SessionState.create()
    session_state["session_id"] = session.session_id
    manager.get_session.return_value = session

    result = app.get_or_create_session(lifecycle, manager)

    assert result == session.session_id
    manager.get_session.assert_called_once_with(session.session_id)
    lifecycle.create_session.assert_not_called()


def test_legacy_session_state_object_is_normalized(session_dependencies):
    """Convert a legacy SessionState object into its UUID string."""
    session_state, lifecycle, manager = session_dependencies

    session = SessionState.create()
    session_state["session_id"] = session
    manager.get_session.return_value = session

    result = app.get_or_create_session(lifecycle, manager)

    assert result == session.session_id
    assert isinstance(result, str)
    assert session_state["session_id"] == session.session_id

    manager.get_session.assert_called_once_with(session.session_id)
    lifecycle.create_session.assert_not_called()


def test_missing_previous_session_schedules_replacement(
    session_dependencies,
):
    """Create a replacement when the previously stored session is missing."""
    session_state, lifecycle, manager = session_dependencies

    previous_session = SessionState.create()
    new_session = SessionState.create()

    session_state["session_id"] = previous_session.session_id
    manager.get_session.return_value = None
    lifecycle.create_session.return_value = new_session

    result = app.get_or_create_session(lifecycle, manager)

    assert result == new_session.session_id
    assert session_state["session_id"] == new_session.session_id

    lifecycle.create_session.assert_called_once_with(
        previous_session_id=previous_session.session_id
    )


def test_invalid_previous_session_id_creates_fresh_session(
    session_dependencies,
):
    """Create a fresh session when the stored session ID is invalid."""
    session_state, lifecycle, manager = session_dependencies

    new_session = SessionState.create()
    session_state["session_id"] = "invalid-session-id"
    manager.get_session.side_effect = ValueError("Invalid session ID")
    lifecycle.create_session.return_value = new_session

    result = app.get_or_create_session(lifecycle, manager)

    assert result == new_session.session_id
    assert session_state["session_id"] == new_session.session_id

    lifecycle.create_session.assert_called_once_with(
        previous_session_id=None
    )


def test_existing_session_restores_persisted_corpus_state(
    session_dependencies,
):
    """Restore the persisted generation and version when reusing a session."""
    session_state, lifecycle, manager = session_dependencies

    session = SessionState.create()
    generation_id = str(uuid4())
    session.corpus_generation = generation_id

    session_state["session_id"] = session.session_id
    manager.get_session.return_value = session

    corpus_coordinator = MagicMock()
    semantic_cache = MagicMock()
    semantic_cache.get_corpus_version.return_value = "4"

    result = app.get_or_create_session(
        lifecycle,
        manager,
        corpus_coordinator,
        semantic_cache,
    )

    assert result == session.session_id

    semantic_cache.get_corpus_version.assert_called_once_with(
        session.session_id
    )
    corpus_coordinator.restore.assert_called_once_with(
        session.session_id,
        generation_id,
        "4",
    )

    lifecycle.create_session.assert_not_called()


def test_session_restoration_does_not_overwrite_newer_generation(
    session_dependencies,
):
    """Do not roll back a newer in-memory generation during restoration."""
    session_state, lifecycle, manager = session_dependencies

    session = SessionState.create()
    persisted_generation = str(uuid4())
    newer_generation = str(uuid4())

    session.corpus_generation = persisted_generation
    session_state["session_id"] = session.session_id
    manager.get_session.return_value = session

    corpus_coordinator = CorpusCoordinator()
    corpus_coordinator.restore(
        session.session_id,
        newer_generation,
        "5",
    )

    semantic_cache = MagicMock()
    semantic_cache.get_corpus_version.return_value = "4"

    result = app.get_or_create_session(
        lifecycle,
        manager,
        corpus_coordinator,
        semantic_cache,
    )

    snapshot = corpus_coordinator.snapshot(session.session_id)

    assert result == session.session_id
    assert snapshot.generation_id == newer_generation
    assert snapshot.corpus_version == "5"

    lifecycle.create_session.assert_not_called()
