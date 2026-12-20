
"""Tests for thread-safe corpus generation coordination."""

# pylint: disable=redefined-outer-name

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from backend.corpus_coordinator import (
    DEFAULT_CORPUS_VERSION,
    DEFAULT_GENERATION,
    CorpusCoordinator,
)


@pytest.fixture
def coordinator():
    """Create a fresh corpus coordinator for each test."""
    return CorpusCoordinator()


@pytest.fixture
def session_id():
    """Return a valid session UUID."""
    return str(uuid4())


def test_initial_snapshot_uses_default_state(coordinator, session_id):
    """A new session should use the legacy generation and version zero."""
    snapshot = coordinator.snapshot(session_id)

    assert snapshot.session_id == session_id
    assert snapshot.generation_id == DEFAULT_GENERATION
    assert snapshot.corpus_version == DEFAULT_CORPUS_VERSION


def test_activate_updates_generation_and_version(
    coordinator,
    session_id,
):
    """Activation should publish the supplied generation and version."""
    snapshot = coordinator.activate(
        session_id,
        "generation-1",
        "1",
    )

    assert snapshot.session_id == session_id
    assert snapshot.generation_id == "generation-1"
    assert snapshot.corpus_version == "1"

    current = coordinator.snapshot(session_id)

    assert current == snapshot


def test_activate_allows_same_corpus_version(
    coordinator,
    session_id,
):
    """Activation should allow an unchanged corpus version."""
    coordinator.activate(
        session_id,
        "generation-1",
        "1",
    )

    snapshot = coordinator.activate(
        session_id,
        "generation-2",
        "1",
    )

    assert snapshot.generation_id == "generation-2"
    assert snapshot.corpus_version == "1"


def test_activate_rejects_older_corpus_version(
    coordinator,
    session_id,
):
    """Activation must not move the corpus version backwards."""
    coordinator.activate(
        session_id,
        "generation-2",
        "2",
    )

    with pytest.raises(
        ValueError,
        match="older corpus version",
    ):
        coordinator.activate(
            session_id,
            "generation-1",
            "1",
        )

    snapshot = coordinator.snapshot(session_id)

    assert snapshot.generation_id == "generation-2"
    assert snapshot.corpus_version == "2"


def test_activate_with_cache_version_calls_callback(
    coordinator,
    session_id,
):
    """Activation should use the version returned by its callback."""
    callback_calls = []

    def get_new_version():
        callback_calls.append(True)
        return "1"

    snapshot = coordinator.activate_with_cache_version(
        session_id,
        "generation-1",
        get_new_version,
    )

    assert callback_calls == [True]
    assert snapshot.generation_id == "generation-1"
    assert snapshot.corpus_version == "1"


def test_activate_with_cache_version_preserves_state_on_callback_failure(
    coordinator,
    session_id,
):
    """A callback failure must leave the previous state unchanged."""
    coordinator.activate(
        session_id,
        "generation-1",
        "1",
    )

    def failing_callback():
        raise RuntimeError("Cache invalidation failed.")

    with pytest.raises(
        RuntimeError,
        match="Cache invalidation failed",
    ):
        coordinator.activate_with_cache_version(
            session_id,
            "generation-2",
            failing_callback,
        )

    snapshot = coordinator.snapshot(session_id)

    assert snapshot.generation_id == "generation-1"
    assert snapshot.corpus_version == "1"


def test_activate_with_cache_version_rejects_older_version(
    coordinator,
    session_id,
):
    """A callback must not activate an older corpus version."""
    coordinator.activate(
        session_id,
        "generation-2",
        "2",
    )

    with pytest.raises(
        ValueError,
        match="older corpus version",
    ):
        coordinator.activate_with_cache_version(
            session_id,
            "generation-1",
            lambda: "1",
        )

    snapshot = coordinator.snapshot(session_id)

    assert snapshot.generation_id == "generation-2"
    assert snapshot.corpus_version == "2"


@pytest.mark.parametrize(
    "invalid_session_id",
    [
        "",
        "   ",
        "not-a-uuid",
        None,
    ],
)
def test_snapshot_rejects_invalid_session_id(
    coordinator,
    invalid_session_id,
):
    """Snapshot must reject invalid session identifiers."""
    with pytest.raises(ValueError):
        coordinator.snapshot(invalid_session_id)


@pytest.mark.parametrize(
    ("generation_id", "corpus_version"),
    [
        ("", "1"),
        ("   ", "1"),
        ("x" * 129, "1"),
        ("generation-1", ""),
        ("generation-1", "-1"),
        ("generation-1", "abc"),
    ],
)
def test_activate_rejects_invalid_values(
    coordinator,
    session_id,
    generation_id,
    corpus_version,
):
    """Activation must validate generation identifiers and versions."""
    with pytest.raises(ValueError):
        coordinator.activate(
            session_id,
            generation_id,
            corpus_version,
        )


def test_remove_session_restores_default_snapshot(
    coordinator,
    session_id,
):
    """Removing a session should remove its active in-memory state."""
    coordinator.activate(
        session_id,
        "generation-1",
        "1",
    )

    coordinator.remove_session(session_id)

    snapshot = coordinator.snapshot(session_id)

    assert snapshot.generation_id == DEFAULT_GENERATION
    assert snapshot.corpus_version == DEFAULT_CORPUS_VERSION


def test_sessions_have_independent_corpus_states(
    coordinator,
    session_id,
):
    """Activating one session must not change another session."""
    other_session_id = str(uuid4())

    coordinator.activate(
        session_id,
        "generation-1",
        "1",
    )

    first = coordinator.snapshot(session_id)
    second = coordinator.snapshot(other_session_id)

    assert first.generation_id == "generation-1"
    assert first.corpus_version == "1"

    assert second.generation_id == DEFAULT_GENERATION
    assert second.corpus_version == DEFAULT_CORPUS_VERSION


def test_concurrent_snapshots_remain_consistent(
    coordinator,
    session_id,
):
    """Concurrent snapshots should each contain a consistent state."""
    coordinator.activate(
        session_id,
        "generation-1",
        "1",
    )

    barrier = Barrier(8)

    def capture_snapshot(_):
        barrier.wait()
        return coordinator.snapshot(session_id)

    with ThreadPoolExecutor(max_workers=8) as executor:
        snapshots = list(
            executor.map(capture_snapshot, range(8))
        )

    assert len(snapshots) == 8

    for snapshot in snapshots:
        assert snapshot.generation_id == "generation-1"
        assert snapshot.corpus_version == "1"
