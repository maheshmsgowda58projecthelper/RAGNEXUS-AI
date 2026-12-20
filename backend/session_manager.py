
"""Redis-backed session registry with local JSON recovery copies."""

import json
import logging
import os
from pathlib import Path
from threading import RLock
from uuid import UUID

from backend.config import get_settings
from backend.state import SessionState

logger = logging.getLogger(__name__)


class SessionManager:
    """Manage session metadata using Redis as the shared source of truth."""

    def __init__(
        self,
        storage_dir: str | None = None,
        session_cache=None,
    ) -> None:
        """Initialize session storage and configure Redis when available."""
        settings = get_settings()

        self.storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else Path(settings.session_storage_dir) / "registry"
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.ttl_minutes = settings.session_ttl_minutes
        self.session_cache = session_cache
        self._redis_client = None
        self._owns_redis_client = False
        self._lock = RLock()

        # Used only by the local-file fallback. Redis deployments use an
        # atomic cleanup_pending flag stored with the session record.
        self._local_cleanup_pending: set[str] = set()

        # Automatically configure Redis when no cache is injected.
        if self.session_cache is None and settings.redis_url is not None:
            # Keep these imports lazy to avoid unnecessary Redis dependencies.
            from backend.redis_client import RedisClient  # pylint: disable=import-outside-toplevel
            from backend.session_cache import SessionCache  # pylint: disable=import-outside-toplevel

            self._redis_client = RedisClient()
            self._owns_redis_client = True

            try:
                if not self._redis_client.ping():
                    raise ConnectionError("Redis connection failed.")

                self.session_cache = SessionCache(self._redis_client)

            except Exception:
                self._redis_client.close()
                self._redis_client = None
                self._owns_redis_client = False
                raise

        if self.session_cache is None and settings.redis_required:
            raise RuntimeError(
                "Redis is required but no Redis session cache is configured."
            )

    @staticmethod
    def _validated_id(session_id: str) -> str:
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    def _session_path(self, session_id: str) -> Path:
        sid = self._validated_id(session_id)
        return self.storage_dir / f"{sid}.json"

    def _write_local_copy(self, session: SessionState) -> None:
        destination = self._session_path(session.session_id)
        temporary = destination.with_suffix(".tmp")

        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(session.to_dict(), file, indent=2)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary, destination)

        finally:
            if temporary.exists():
                temporary.unlink()

    def _write_session(self, session: SessionState) -> None:
        # Redis must succeed before the session is considered persisted.
        if self.session_cache is not None:
            self.session_cache.save_session(session)

        # Local JSON is a recovery copy, not the shared source of truth.
        try:
            self._write_local_copy(session)

        except OSError:
            logger.exception(
                "Could not update local recovery copy for session %s",
                session.session_id,
            )

    def create_session(self) -> SessionState:
        """Create and persist a new session."""
        with self._lock:
            session = SessionState.create()
            self._write_session(session)
            return session

    def get_session(self, session_id: str) -> SessionState | None:
        """Retrieve a session by ID from Redis or local recovery storage."""
        sid = self._validated_id(session_id)

        with self._lock:
            if self.session_cache is not None:
                # Do not fall back to local JSON when Redis has no record.
                # Doing so could resurrect a deleted or expired session.
                return self.session_cache.get_session(sid)

            path = self._session_path(sid)

            if not path.exists():
                return None

            with path.open("r", encoding="utf-8") as file:
                session = SessionState.from_dict(json.load(file))

            if session.session_id != sid:
                raise ValueError("Session registry ID mismatch")

            return session

    def touch_session(self, session_id: str) -> SessionState:
        """Update activity for an existing session unless cleanup is pending."""
        sid = self._validated_id(session_id)

        with self._lock:
            session = self.get_session(sid)

            if session is None:
                raise KeyError(f"Session not found: {sid}")

            if self.session_cache is not None:
                # Inspect the cache class itself. This avoids treating
                # dynamically generated MagicMock attributes as real methods.
                atomic_touch = getattr(
                    type(self.session_cache),
                    "touch_session",
                    None,
                )

                if callable(atomic_touch):
                    touched = atomic_touch(
                        self.session_cache,
                        session,
                    )

                    if not touched:
                        raise TimeoutError(
                            "Session is being cleaned up and cannot be "
                            f"touched: {sid}"
                        )

                    try:
                        self._write_local_copy(session)

                    except OSError:
                        logger.exception(
                            "Could not update local recovery copy "
                            "for session %s",
                            sid,
                        )

                    return session

                # Compatibility with older cache implementations that
                # expose save_session() but do not implement touch_session().
                session.touch()
                self._write_session(session)
                return session

            if sid in self._local_cleanup_pending:
                raise TimeoutError(
                    "Session is being cleaned up and cannot be "
                    f"touched: {sid}"
                )

            session.touch()
            self._write_session(session)
            return session

    def mark_cleanup(
        self,
        session_id: str,
        reason: str,
        expected_last_activity=None,
    ) -> bool | None:
        """Fence a session against new activity before deleting its resources.

        Redis-backed sessions use an atomic compare-and-set operation.
        The local fallback is protected by this manager's process-local lock.

        None means the registry record is already absent.
        """
        sid = self._validated_id(session_id)

        with self._lock:
            if self.session_cache is not None:
                mark_cleanup = getattr(
                    self.session_cache,
                    "mark_cleanup",
                    None,
                )

                if callable(mark_cleanup):
                    expected = (
                        expected_last_activity.isoformat()
                        if expected_last_activity is not None
                        else None
                    )

                    return mark_cleanup(
                        sid,
                        reason,
                        expected_last_activity=expected,
                    )

            session = self.get_session(sid)

            if session is None:
                return None

            if (
                expected_last_activity is not None
                and session.last_activity != expected_last_activity
            ):
                return False

            self._local_cleanup_pending.add(sid)
            return True

    def find_expired_sessions(self, now=None) -> list[SessionState]:
        """Find sessions that have exceeded the configured inactivity TTL."""
        with self._lock:
            if self.session_cache is not None:
                # Redis owns the shared expiry index.
                return self.session_cache.find_expired_sessions(now)

            found = []

            for path in self.storage_dir.glob("*.json"):
                try:
                    session = self.get_session(path.stem)

                    if session and session.is_expired(
                        self.ttl_minutes,
                        now,
                    ):
                        found.append(session)

                except (ValueError, OSError, json.JSONDecodeError):
                    logger.exception(
                        "Could not inspect session file %s",
                        path.name,
                    )

            return found

    def delete_session_record(self, session_id: str) -> bool:
        """Delete a session record from Redis and its local recovery copy."""
        sid = self._validated_id(session_id)

        with self._lock:
            deleted = False

            # Delete from Redis first. If this fails, preserve the local copy.
            if self.session_cache is not None:
                deleted = self.session_cache.delete_session(sid)

            path = self._session_path(sid)

            if path.exists():
                path.unlink()
                deleted = True

            self._local_cleanup_pending.discard(sid)
            return deleted

    def close(self) -> None:
        """Close only the Redis connection owned by this manager."""
        if self._owns_redis_client and self._redis_client is not None:
            self._redis_client.close()
            self._redis_client = None
            self._owns_redis_client = False
