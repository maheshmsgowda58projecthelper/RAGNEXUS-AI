
"""Coordinate active document-corpus generations for isolated sessions."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID


DEFAULT_GENERATION = "legacy"
DEFAULT_CORPUS_VERSION = "0"


@dataclass(frozen=True, slots=True)
class CorpusSnapshot:
    """Immutable corpus generation and cache version for one request."""

    session_id: str
    generation_id: str
    corpus_version: str


@dataclass(frozen=True, slots=True)
class _CorpusState:
    """Active corpus state maintained for a session."""

    generation_id: str = DEFAULT_GENERATION
    corpus_version: str = DEFAULT_CORPUS_VERSION


class CorpusCoordinator:
    """Thread-safe coordinator for per-session corpus generations."""

    def __init__(self) -> None:
        self._states: dict[str, _CorpusState] = {}
        self._session_locks: dict[str, threading.RLock] = {}
        self._registry_lock = threading.RLock()

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Validate and return a UUID session identifier."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty UUID string.")

        try:
            return str(UUID(session_id))
        except (ValueError, AttributeError) as exc:
            raise ValueError("session_id must be a valid UUID.") from exc

    @staticmethod
    def _validate_generation_id(generation_id: str) -> str:
        """Validate a corpus generation identifier."""
        if (
            not isinstance(generation_id, str)
            or not generation_id.strip()
            or len(generation_id) > 128
        ):
            raise ValueError(
                "generation_id must be a non-empty string "
                "of at most 128 characters."
            )

        return generation_id

    @staticmethod
    def _validate_corpus_version(corpus_version: str) -> str:
        """Validate a non-negative integer corpus version."""
        if (
            not isinstance(corpus_version, str)
            or not corpus_version.isdigit()
        ):
            raise ValueError(
                "corpus_version must be a non-negative integer string."
            )

        return corpus_version

    def _get_session_lock(self, session_id: str) -> threading.RLock:
        """Get or create the lock belonging to a session."""
        with self._registry_lock:
            lock = self._session_locks.get(session_id)

            if lock is None:
                lock = threading.RLock()
                self._session_locks[session_id] = lock

            return lock

    def snapshot(self, session_id: str) -> CorpusSnapshot:
        """Capture the active generation and version consistently."""
        session_id = self._validate_session_id(session_id)
        lock = self._get_session_lock(session_id)

        with lock:
            state = self._states.get(session_id, _CorpusState())

            return CorpusSnapshot(
                session_id=session_id,
                generation_id=state.generation_id,
                corpus_version=state.corpus_version,
            )

    def restore(
        self,
        session_id: str,
        generation_id: str,
        corpus_version: str,
    ) -> CorpusSnapshot:
        """Restore persisted corpus state after an application restart.

        The caller must obtain the generation from the persisted session
        record and the version from the semantic cache.

        Restoration never replaces a newer in-memory state with an older
        persisted state. If the versions match but generations differ,
        the persisted state is considered inconsistent.
        """
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)
        corpus_version = self._validate_corpus_version(corpus_version)

        lock = self._get_session_lock(session_id)

        with lock:
            current = self._states.get(session_id)

            if current is not None:
                current_version = int(current.corpus_version)
                restored_version = int(corpus_version)

                if restored_version < current_version:
                    return CorpusSnapshot(
                        session_id=session_id,
                        generation_id=current.generation_id,
                        corpus_version=current.corpus_version,
                    )

                if (
                    restored_version == current_version
                    and generation_id != current.generation_id
                ):
                    raise ValueError(
                        "Persisted corpus generation does not match "
                        "the current generation for the same version."
                    )

            self._states[session_id] = _CorpusState(
                generation_id=generation_id,
                corpus_version=corpus_version,
            )

            return CorpusSnapshot(
                session_id=session_id,
                generation_id=generation_id,
                corpus_version=corpus_version,
            )

    def activate(
        self,
        session_id: str,
        generation_id: str,
        corpus_version: str,
    ) -> CorpusSnapshot:
        """Publish a fully prepared corpus generation."""
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)
        corpus_version = self._validate_corpus_version(corpus_version)

        lock = self._get_session_lock(session_id)

        with lock:
            current = self._states.get(session_id, _CorpusState())

            if int(corpus_version) < int(current.corpus_version):
                raise ValueError(
                    "Cannot activate a corpus with an older corpus version."
                )

            self._states[session_id] = _CorpusState(
                generation_id=generation_id,
                corpus_version=corpus_version,
            )

            return CorpusSnapshot(
                session_id=session_id,
                generation_id=generation_id,
                corpus_version=corpus_version,
            )

    def activate_with_cache_version(
        self,
        session_id: str,
        generation_id: str,
        get_new_corpus_version: Callable[[], str],
    ) -> CorpusSnapshot:
        """Persist and activate a generation while holding the session lock.

        The callback must perform the required semantic-cache operation
        and return the resulting corpus version.

        If the callback fails or returns an invalid version, the active
        in-memory generation remains unchanged.
        """
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)

        lock = self._get_session_lock(session_id)

        with lock:
            current = self._states.get(session_id, _CorpusState())

            corpus_version = self._validate_corpus_version(
                get_new_corpus_version()
            )

            if int(corpus_version) < int(current.corpus_version):
                raise ValueError(
                    "Cannot activate a corpus with an older corpus version."
                )

            self._states[session_id] = _CorpusState(
                generation_id=generation_id,
                corpus_version=corpus_version,
            )

            return CorpusSnapshot(
                session_id=session_id,
                generation_id=generation_id,
                corpus_version=corpus_version,
            )

    def remove_session(self, session_id: str) -> None:
        """Remove coordinator state when a session is permanently cleaned up."""
        session_id = self._validate_session_id(session_id)
        lock = self._get_session_lock(session_id)

        with lock:
            self._states.pop(session_id, None)
