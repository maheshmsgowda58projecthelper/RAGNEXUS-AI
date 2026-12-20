
"""Redis-backed session metadata and expiry index."""

import json
from dataclasses import replace
from datetime import datetime, timezone
from uuid import UUID

from backend.config import get_settings
from backend.redis_client import RedisClient
from backend.state import (
    DEFAULT_CORPUS_GENERATION,
    SessionState,
)


class SessionCache:
    """Store session records in Redis with a sorted-set expiry index.

    Activity updates and cleanup claims are serialized by Redis Lua scripts.
    This prevents a cleanup worker from claiming an inactivity-expired session
    after a concurrent request has already refreshed it.
    """

    _TOUCH_SCRIPT = """
    local raw = redis.call('GET', KEYS[1])
    if not raw then
        return {-1, ''}
    end

    local current = cjson.decode(raw)

    if current['cleanup_pending'] then
        return {0, ''}
    end

    local updated = cjson.decode(ARGV[1])

    -- Preserve the latest generation from Redis. The caller's session
    -- object may have been loaded before another request activated a
    -- newer corpus generation.
    local generation = current['corpus_generation']
        or 'legacy'

    updated['corpus_generation'] = generation

    redis.call(
        'SET',
        KEYS[1],
        cjson.encode(updated),
        'EX',
        ARGV[3]
    )

    redis.call('ZADD', KEYS[2], ARGV[2], ARGV[4])

    return {1, generation}
    """

    _MARK_CLEANUP_SCRIPT = """
    local raw = redis.call('GET', KEYS[1])
    if not raw then
        return -1
    end

    local current = cjson.decode(raw)

    if ARGV[1] ~= '' and current['last_activity'] ~= ARGV[1] then
        return 0
    end

    current['cleanup_pending'] = true
    current['cleanup_reason'] = ARGV[2]

    redis.call(
        'SET',
        KEYS[1],
        cjson.encode(current),
        'EX',
        ARGV[3]
    )

    return 1
    """

    def __init__(self, redis_client) -> None:
        """Initialize the Redis session cache."""
        self.redis = RedisClient.get_client(redis_client)

        settings = get_settings()
        self.prefix = settings.redis_key_prefix
        self.ttl_seconds = settings.session_ttl_seconds
        self.retention_seconds = settings.session_registry_retention_seconds
        self.index_key = f"{self.prefix}:sessions:expiry"

    @staticmethod
    def _validated_id(session_id: str) -> str:
        """Validate and normalize a session UUID."""
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    def _key(self, session_id: str) -> str:
        """Build the Redis key for a session record."""
        return f"{self.prefix}:session:{session_id}"

    def save_session(self, session: SessionState) -> None:
        """Save a session and update its expiry index."""
        sid = self._validated_id(session.session_id)
        expires_at = session.last_activity.timestamp() + self.ttl_seconds

        pipe = self.redis.pipeline(transaction=True)
        pipe.set(
            self._key(sid),
            json.dumps(session.to_dict()),
            ex=self.ttl_seconds + self.retention_seconds,
        )
        pipe.zadd(self.index_key, {sid: expires_at})
        pipe.execute()

    def get_session(self, session_id: str) -> SessionState | None:
        """Retrieve a session record from Redis."""
        sid = self._validated_id(session_id)
        raw = self.redis.get(self._key(sid))

        return SessionState.from_dict(json.loads(raw)) if raw else None

    def touch_session(self, session: SessionState) -> bool:
        """Atomically refresh activity unless cleanup has been claimed.

        The generation stored in Redis takes precedence over a potentially
        stale generation in the caller's session object.
        """
        sid = self._validated_id(session.session_id)

        # Update a copy so a rejected Redis operation cannot mutate the
        # caller's session object.
        updated_session = replace(session)
        updated_session.touch()

        expires_at = (
            updated_session.last_activity.timestamp() + self.ttl_seconds
        )

        result = self.redis.eval(
            self._TOUCH_SCRIPT,
            2,
            self._key(sid),
            self.index_key,
            json.dumps(updated_session.to_dict()),
            expires_at,
            self.ttl_seconds + self.retention_seconds,
            sid,
        )

        touched = int(result[0]) == 1

        if touched:
            # Reflect the successful Redis update in the caller's object.
            session.last_activity = updated_session.last_activity

            # Lua returns the generation that was current in Redis when
            # the touch operation executed.
            generation = result[1]

            if isinstance(generation, bytes):
                generation = generation.decode("utf-8")

            session.corpus_generation = (
                generation or DEFAULT_CORPUS_GENERATION
            )

        return touched

    def mark_cleanup(
        self,
        session_id: str,
        reason: str,
        expected_last_activity: str | None = None,
    ) -> bool | None:
        """Atomically fence a session against further activity.

        Returns None if the session record is absent, False if its activity
        changed since the caller inspected it, and True when cleanup is
        claimed. Once claimed, touch_session refuses to reactivate it.
        """
        sid = self._validated_id(session_id)

        result = self.redis.eval(
            self._MARK_CLEANUP_SCRIPT,
            1,
            self._key(sid),
            expected_last_activity or "",
            reason,
            self.ttl_seconds + self.retention_seconds,
        )

        value = int(result)

        if value == -1:
            return None

        return value == 1

    def find_expired_sessions(
        self,
        now: datetime | None = None,
    ) -> list[SessionState]:
        """Find sessions whose inactivity timeout has elapsed."""
        current = now or datetime.now(timezone.utc)

        due_ids = self.redis.zrangebyscore(
            self.index_key,
            "-inf",
            current.timestamp(),
        )

        expired = []

        for sid in due_ids:
            session = self.get_session(sid)

            if session is None:
                self.redis.zrem(self.index_key, sid)

            elif session.is_expired(
                ttl_minutes=get_settings().session_ttl_minutes,
                now=current,
            ):
                expired.append(session)

        return expired

    def delete_session(self, session_id: str) -> bool:
        """Delete a session record and remove its expiry-index entry."""
        sid = self._validated_id(session_id)

        pipe = self.redis.pipeline(transaction=True)
        pipe.delete(self._key(sid))
        pipe.zrem(self.index_key, sid)

        results = pipe.execute()

        return bool(results[0])
