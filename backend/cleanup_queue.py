
"""Redis-backed delayed cleanup queue with crash recovery."""

import json
import time
from uuid import UUID, uuid4

from backend.config import get_settings


class CleanupQueue:
    """Manage durable cleanup jobs using Redis sorted sets and leases."""

    JOB_TTL_SECONDS = 7 * 86400
    FAILED_TTL_SECONDS = 30 * 86400
    CLAIM_TIMEOUT_SECONDS = 300

    _ENQUEUE_SCRIPT = """
    local existing = redis.call('GET', KEYS[3])

    if existing then
        local existing_job_key = ARGV[5] .. existing
        local existing_payload = redis.call('GET', existing_job_key)

        if existing_payload then
            local existing_job = cjson.decode(existing_payload)
            local new_reason = ARGV[6]
            local should_update = (
                new_reason == 'explicit-end-session'
                or (
                    new_reason == 'browser-refresh'
                    and existing_job['reason'] == 'inactivity-timeout'
                )
            )

            if should_update then
                existing_job['reason'] = new_reason

                redis.call(
                    'SET',
                    existing_job_key,
                    cjson.encode(existing_job),
                    'EX',
                    ARGV[4]
                )

                -- Expedite only jobs that are not currently being processed.
                if not redis.call('ZSCORE', KEYS[4], existing) then
                    redis.call('ZADD', KEYS[1], ARGV[7], existing)
                end
            else
                -- Keep the existing reason but refresh the job lifetime.
                redis.call(
                    'SET',
                    existing_job_key,
                    existing_payload,
                    'EX',
                    ARGV[4]
                )
            end

            -- Keep deduplication alive while the job exists.
            redis.call('SET', KEYS[3], existing, 'EX', ARGV[4])

            return existing
        end

        redis.call('DEL', KEYS[3])
    end

    redis.call('SET', KEYS[3], ARGV[1], 'EX', ARGV[4])
    redis.call('SET', KEYS[2], ARGV[2], 'EX', ARGV[4])
    redis.call('ZADD', KEYS[1], ARGV[3], ARGV[1])

    return ARGV[1]
    """

    _CLAIM_SCRIPT = """
    -- Recover jobs whose processing leases have expired.
    local expired = redis.call(
        'ZRANGEBYSCORE', KEYS[2], '-inf', ARGV[1]
    )

    for _, id in ipairs(expired) do
        redis.call('ZREM', KEYS[2], id)

        local job_key = ARGV[3] .. id
        local payload = redis.call('GET', job_key)

        if payload then
            local job = cjson.decode(payload)

            if job['claim_token'] then
                job['claim_token'] = nil
            end

            if job['lease_until'] then
                job['lease_until'] = nil
            end

            redis.call(
                'SET',
                job_key,
                cjson.encode(job),
                'EX',
                ARGV[5]
            )

            -- Restore deduplication only when the key is absent
            -- or already belongs to this recovered job.
            local dedupe_key = ARGV[6] .. job['session_id']
            local current = redis.call('GET', dedupe_key)

            if not current or current == id then
                redis.call(
                    'SET',
                    dedupe_key,
                    id,
                    'EX',
                    ARGV[5]
                )
            end

            redis.call('ZADD', KEYS[1], ARGV[1], id)
        else
            -- Payload expired or disappeared. Remove stale queue entries.
            redis.call('ZREM', KEYS[1], id)
        end
    end

    -- Claim one due job atomically.
    local ids = redis.call(
        'ZRANGEBYSCORE',
        KEYS[1],
        '-inf',
        ARGV[1],
        'LIMIT',
        0,
        1
    )

    if #ids == 0 then
        return nil
    end

    local id = ids[1]
    redis.call('ZREM', KEYS[1], id)

    local job_key = ARGV[3] .. id
    local payload = redis.call('GET', job_key)

    if not payload then
        return nil
    end

    local job = cjson.decode(payload)

    job['claim_token'] = ARGV[4]
    job['lease_until'] = tonumber(ARGV[1]) + tonumber(ARGV[2])

    redis.call(
        'SET',
        job_key,
        cjson.encode(job),
        'EX',
        ARGV[5]
    )

    redis.call(
        'ZADD',
        KEYS[2],
        job['lease_until'],
        id
    )

    -- Refresh deduplication for the claimed job without overwriting
    -- a key that belongs to a different job.
    local dedupe_key = ARGV[6] .. job['session_id']
    local current = redis.call('GET', dedupe_key)

    if not current or current == id then
        redis.call(
            'SET',
            dedupe_key,
            id,
            'EX',
            ARGV[5]
        )
    end

    return cjson.encode(job)
    """

    _COMPLETE_SCRIPT = """
    local payload = redis.call('GET', KEYS[1])

    if not payload then
        return 0
    end

    local job = cjson.decode(payload)

    if job['claim_token'] ~= ARGV[1] then
        return 0
    end

    redis.call('DEL', KEYS[1])
    redis.call('ZREM', KEYS[2], ARGV[2])
    redis.call('ZREM', KEYS[3], ARGV[2])

    -- Derive the deduplication key atomically from the job payload.
    local dedupe_key = ARGV[3] .. job['session_id']
    local current = redis.call('GET', dedupe_key)

    if current == ARGV[2] then
        redis.call('DEL', dedupe_key)
    end

    return 1
    """

    _RETRY_SCRIPT = """
    local payload = redis.call('GET', KEYS[1])

    if not payload then
        return 0
    end

    local job = cjson.decode(payload)

    -- Only the current lease owner may retry.
    if job['claim_token'] ~= ARGV[1] then
        return 0
    end

    redis.call('ZREM', KEYS[2], ARGV[2])

    -- Increment attempts inside the same atomic operation.
    job['attempts'] = tonumber(job['attempts'] or 0) + 1

    -- Remove the old claim before persisting or requeueing.
    job['claim_token'] = nil
    job['lease_until'] = nil

    if job['attempts'] >= tonumber(ARGV[3]) then
        redis.call(
            'SET',
            KEYS[4],
            cjson.encode(job),
            'EX',
            ARGV[6]
        )

        redis.call('DEL', KEYS[1])
        redis.call('ZREM', KEYS[3], ARGV[2])

        local dedupe_key = ARGV[7] .. job['session_id']
        local current = redis.call('GET', dedupe_key)

        if current == ARGV[2] then
            redis.call('DEL', dedupe_key)
        end

        return 2
    end

    redis.call(
        'SET',
        KEYS[1],
        cjson.encode(job),
        'EX',
        ARGV[5]
    )

    redis.call('ZADD', KEYS[3], ARGV[4], ARGV[2])

    -- Restore or refresh deduplication without overwriting another job.
    local dedupe_key = ARGV[7] .. job['session_id']
    local current = redis.call('GET', dedupe_key)

    if not current or current == ARGV[2] then
        redis.call(
            'SET',
            dedupe_key,
            ARGV[2],
            'EX',
            ARGV[5]
        )
    end

    return 1
    """

    def __init__(
        self,
        redis_client,
        claim_timeout_seconds: int | None = None,
    ) -> None:
        client = getattr(redis_client, "client", None)

        self.redis = (
            client
            if client is not None and not callable(client)
            else redis_client
        )

        settings = get_settings()
        self.prefix = settings.redis_key_prefix

        self.queue_key = f"{self.prefix}:cleanup:due"
        self.processing_key = f"{self.prefix}:cleanup:processing"
        self.job_prefix = f"{self.prefix}:cleanup:job:"

        self.claim_timeout_seconds = (
            self.CLAIM_TIMEOUT_SECONDS
            if claim_timeout_seconds is None
            else claim_timeout_seconds
        )

        if (
            isinstance(self.claim_timeout_seconds, bool)
            or not isinstance(self.claim_timeout_seconds, int)
            or self.claim_timeout_seconds < 1
        ):
            raise ValueError("Claim timeout must be a positive integer.")

    def _dedupe_key(self, session_id: str) -> str:
        return f"{self.prefix}:cleanup:scheduled:{session_id}"

    def _job_key(self, job_id: str) -> str:
        return self.job_prefix + job_id

    def enqueue(
        self,
        session_id: str,
        reason: str = "session-ended",
        delay_seconds: int = 0,
    ) -> str:
        """Add a delayed cleanup job, deduplicated by session ID."""
        try:
            session_id = str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

        if (
            isinstance(delay_seconds, bool)
            or not isinstance(delay_seconds, int)
            or delay_seconds < 0
        ):
            raise ValueError(
                "delay_seconds must be a non-negative integer"
            )

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string.")

        job_id = str(uuid4())
        now = time.time()

        payload = {
            "job_id": job_id,
            "session_id": session_id,
            "reason": reason,
            "attempts": 0,
            "created_at": now,
        }

        result = self.redis.eval(
            self._ENQUEUE_SCRIPT,
            4,
            self.queue_key,
            self._job_key(job_id),
            self._dedupe_key(session_id),
            self.processing_key,
            job_id,
            json.dumps(payload),
            now + delay_seconds,
            self.JOB_TTL_SECONDS,
            self.job_prefix,
            reason,
            now,
        )

        return result.decode() if isinstance(result, bytes) else result

    def claim_due(self) -> dict | None:
        """Atomically claim one due job and recover expired processing leases."""
        claim_token = str(uuid4())

        result = self.redis.eval(
            self._CLAIM_SCRIPT,
            2,
            self.queue_key,
            self.processing_key,
            time.time(),
            self.claim_timeout_seconds,
            self.job_prefix,
            claim_token,
            self.JOB_TTL_SECONDS,
            f"{self.prefix}:cleanup:scheduled:",
        )

        if not result:
            return None

        if isinstance(result, bytes):
            result = result.decode()

        return json.loads(result)

    def complete(self, job_id: str, claim_token: str) -> bool:
        """Complete a claimed job if the supplied lease token is valid."""
        result = self.redis.eval(
            self._COMPLETE_SCRIPT,
            3,
            self._job_key(job_id),
            self.processing_key,
            self.queue_key,
            claim_token,
            job_id,
            f"{self.prefix}:cleanup:scheduled:",
        )

        return bool(result)

    def retry(
        self,
        job: dict,
        delay_seconds: int | None = None,
    ) -> bool:
        """Retry a claimed job or move it to the failed queue at its limit."""
        settings = get_settings()

        if delay_seconds is None:
            delay_seconds = settings.cleanup_retry_seconds

        if (
            isinstance(delay_seconds, bool)
            or not isinstance(delay_seconds, int)
            or delay_seconds < 0
        ):
            raise ValueError(
                "delay_seconds must be a non-negative integer"
            )

        if not isinstance(job, dict):
            raise ValueError("job must be a dictionary")

        job_id = job.get("job_id")
        claim_token = job.get("claim_token")

        if not job_id or not claim_token:
            return False

        result = self.redis.eval(
            self._RETRY_SCRIPT,
            4,
            self._job_key(job_id),
            self.processing_key,
            self.queue_key,
            f"{self.prefix}:cleanup:failed:{job_id}",
            claim_token,
            job_id,
            settings.cleanup_max_attempts,
            time.time() + delay_seconds,
            self.JOB_TTL_SECONDS,
            self.FAILED_TTL_SECONDS,
            f"{self.prefix}:cleanup:scheduled:",
        )

        return result in (1, 2)
