
"""Coordinate safe cleanup across Redis, FAISS, SQLite and Neo4j."""

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from neo4j.exceptions import Neo4jError
from redis.exceptions import RedisError

from backend.errors import (
    COMMON_LOOKUP_ERRORS,
    COMMON_OPERATION_ERRORS,
)
from backend.neo4j import SessionGraphStore
from backend.retriever import SessionKeywordStore, SessionVectorStore
from backend.session_manager import SessionManager

logger = logging.getLogger(__name__)

CLEANUP_ERRORS = (
    RedisError,
    Neo4jError,
    sqlite3.Error,
    *COMMON_OPERATION_ERRORS,
    *COMMON_LOOKUP_ERRORS,
)


@dataclass(frozen=True)
class _ResourceOwnership:
    """Track which cleanup dependencies are owned by this service."""

    session_manager: bool
    vector_store: bool
    graph_store: bool


class SessionCleanup:
    """Delete only data owned by the specified session."""

    def __init__(
        self,
        session_manager: SessionManager | None = None,
        vector_store: SessionVectorStore | None = None,
        graph_store: SessionGraphStore | None = None,
        semantic_cache=None,
        keyword_store: SessionKeywordStore | None = None,
    ) -> None:
        self._ownership = _ResourceOwnership(
            session_manager=session_manager is None,
            vector_store=vector_store is None,
            graph_store=graph_store is None,
        )

        self.session_manager = (
            session_manager if session_manager is not None else SessionManager()
        )
        self.vector_store = (
            vector_store if vector_store is not None else SessionVectorStore()
        )
        self.graph_store = (
            graph_store if graph_store is not None else SessionGraphStore()
        )
        self.semantic_cache = semantic_cache
        self.keyword_store = keyword_store
        self._closed = False

    def prepare_cleanup(self, session_id: str, reason: str) -> bool:
        """Fence the session against new activity before deleting resources."""
        session = self.session_manager.get_session(session_id)
        if session is None:
            return True

        expected_last_activity = None
        if reason == "inactivity-timeout":
            if not session.is_expired(self.session_manager.ttl_minutes):
                return False
            expected_last_activity = session.last_activity

        marker = getattr(self.session_manager, "mark_cleanup", None)
        if not callable(marker):
            # Compatibility with injected legacy session-manager fakes.
            return True

        claimed = marker(
            session_id,
            reason,
            expected_last_activity=expected_last_activity,
        )
        return claimed is not False

    def cleanup_session(self, session_id: str) -> bool:
        """Idempotently delete all resources belonging to one session."""
        try:
            session = self.session_manager.get_session(session_id)
        except CLEANUP_ERRORS:
            logger.exception(
                "Could not inspect session registry: %s", session_id
            )
            return False

        if session is None:
            logger.info(
                "Session registry entry is already absent: %s", session_id
            )

        operations = []

        if self.semantic_cache is not None:
            operations.append(
                ("semantic cache", self.semantic_cache.invalidate_session)
            )

        operations.extend([
            ("FAISS", self.vector_store.delete_session),
            ("Neo4j", self.graph_store.delete_session),
        ])

        if self.keyword_store is not None:
            operations.append(
                ("SQLite keyword index", self.keyword_store.delete_session)
            )

        failed = False

        for resource_name, delete_operation in operations:
            try:
                delete_operation(session_id)
            except CLEANUP_ERRORS:
                failed = True
                logger.exception(
                    "%s cleanup failed for session %s",
                    resource_name,
                    session_id,
                )

        if failed:
            logger.error(
                "Session cleanup incomplete; registry preserved for retry: %s",
                session_id,
            )
            return False

        try:
            self.session_manager.delete_session_record(session_id)
        except CLEANUP_ERRORS:
            logger.exception(
                "Could not delete session registry record: %s", session_id
            )
            return False

        logger.info("Session cleanup completed: %s", session_id)
        return True

    def cleanup_expired_sessions(
        self, now: datetime | None = None
    ) -> dict[str, int]:
        """Find expired sessions and safely clean their associated resources."""
        expired = self.session_manager.find_expired_sessions(now=now)

        cleaned = 0
        failed = 0

        for session in expired:
            try:
                marker = getattr(self.session_manager, "mark_cleanup", None)
                if callable(marker):
                    claimed = marker(
                        session.session_id,
                        "inactivity-timeout",
                        expected_last_activity=getattr(
                            session, "last_activity", None
                        ),
                    )
                    if claimed is False:
                        continue
            except CLEANUP_ERRORS:
                logger.exception(
                    "Could not claim expired session %s",
                    session.session_id,
                )
                failed += 1
                continue

            if self.cleanup_session(session.session_id):
                cleaned += 1
            else:
                failed += 1

        return {
            "expired_found": len(expired),
            "cleaned": cleaned,
            "failed": failed,
        }

    def close(self) -> None:
        """Close only dependencies owned by this cleanup service."""
        if self._closed:
            return

        resources = [
            (
                "graph store",
                self.graph_store,
                self._ownership.graph_store,
            ),
            (
                "vector store",
                self.vector_store,
                self._ownership.vector_store,
            ),
            (
                "session manager",
                self.session_manager,
                self._ownership.session_manager,
            ),
        ]

        for resource_name, resource, owned in resources:
            if not owned:
                continue

            try:
                resource.close()
            except CLEANUP_ERRORS:
                logger.exception(
                    "Could not close owned %s", resource_name
                )

        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("SessionCleanup is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
