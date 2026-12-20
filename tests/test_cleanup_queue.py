
"""Tests for the persistent Redis cleanup queue."""

import json
import time

import fakeredis
import pytest
from backend.cleanup_queue import CleanupQueue


@pytest.fixture(name="redis_client")
def redis_client_fixture():
    """Provide an isolated in-memory Redis client."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture(name="queue")
def cleanup_queue_fixture(redis_client):
    """Create a cleanup queue backed by the test Redis client."""
    return CleanupQueue(redis_client)


def test_enqueue_creates_persistent_job(queue, redis_client):
    """Verify that enqueue stores a persistent cleanup job."""
    session_id = "12345678-1234-5678-1234-567812345678"

    job_id = queue.enqueue(
        session_id,
        reason="explicit-end-session",
    )

    assert job_id

    raw = redis_client.get(f"{queue.job_prefix}{job_id}")
    assert raw is not None

    job = json.loads(raw)
    assert job["session_id"] == session_id
    assert job["reason"] == "explicit-end-session"


def test_enqueue_deduplicates_session_jobs(queue):
    """Ensure multiple cleanup requests reuse the same job."""
    session_id = "12345678-1234-5678-1234-567812345678"

    first = queue.enqueue(session_id, "browser-refresh")
    second = queue.enqueue(session_id, "inactivity-timeout")

    assert first == second


def test_claim_due_returns_job(queue):
    """Claim a due job and verify its lease information."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    job = queue.claim_due()

    assert job is not None
    assert job["job_id"] == job_id
    assert job["session_id"] == session_id
    assert job["claim_token"]
    assert job["lease_until"] > job["created_at"]


def test_claim_due_does_not_claim_future_job(queue):
    """Do not claim a job before its scheduled execution time."""
    queue.enqueue(
        "12345678-1234-5678-1234-567812345678",
        delay_seconds=3600,
    )

    assert queue.claim_due() is None


def test_complete_removes_job_and_deduplication_key(queue, redis_client):
    """Remove the job and its deduplication key after completion."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    job = queue.claim_due()

    assert job is not None
    assert job["job_id"] == job_id
    assert job["claim_token"]

    completed = queue.complete(job_id, job["claim_token"])

    assert completed is True
    assert redis_client.get(f"{queue.job_prefix}{job_id}") is None
    assert redis_client.get(
        f"{queue.prefix}:cleanup:scheduled:{session_id}"
    ) is None


def test_retry_increments_attempt_count(queue, redis_client):
    """Increment attempts and make a retried job claimable again."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    job = queue.claim_due()

    assert job is not None

    retried = queue.retry(job, delay_seconds=0)

    assert retried is True

    raw = redis_client.get(f"{queue.job_prefix}{job_id}")
    updated = json.loads(raw)

    assert updated["attempts"] == 1

    retried_job = queue.claim_due()

    assert retried_job is not None
    assert retried_job["job_id"] == job_id
    assert retried_job["attempts"] == 1


def test_negative_delay_is_rejected(queue):
    """Reject negative delays when scheduling cleanup jobs."""
    with pytest.raises(ValueError, match="delay_seconds"):
        queue.enqueue(
            "12345678-1234-5678-1234-567812345678",
            delay_seconds=-1,
        )


def test_expired_lease_allows_job_to_be_claimed_again(
    queue,
    redis_client,
):
    """Allow another worker to claim a job after its lease expires."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    first_claim = queue.claim_due()

    assert first_claim is not None
    assert first_claim["job_id"] == job_id

    # Simulate a worker crash by expiring its processing lease.
    redis_client.zadd(
        queue.processing_key,
        {job_id: 0},
    )

    second_claim = queue.claim_due()

    assert second_claim is not None
    assert second_claim["job_id"] == job_id
    assert second_claim["claim_token"] != first_claim["claim_token"]

    # The previous worker must not be allowed to complete the job.
    assert queue.complete(
        job_id,
        first_claim["claim_token"],
    ) is False

    # The new worker can complete it.
    assert queue.complete(
        job_id,
        second_claim["claim_token"],
    ) is True


def test_old_claim_token_cannot_retry_job(queue, redis_client):
    """Prevent an expired worker from retrying another worker's job."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    first_claim = queue.claim_due()
    assert first_claim is not None

    # Simulate another worker acquiring a new claim.
    redis_client.zadd(queue.processing_key, {job_id: 0})
    second_claim = queue.claim_due()

    assert second_claim is not None
    assert second_claim["claim_token"] != first_claim["claim_token"]

    # The previous worker must not retry the job.
    assert queue.retry(first_claim, delay_seconds=0) is False

    raw = redis_client.get(f"{queue.job_prefix}{job_id}")
    stored_job = json.loads(raw)

    assert stored_job["attempts"] == 0
    assert stored_job["claim_token"] == second_claim["claim_token"]


def test_expired_lease_restores_deduplication_key(queue, redis_client):
    """Restore the deduplication key when recovering an expired lease."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    first_claim = queue.claim_due()
    assert first_claim is not None

    dedupe_key = f"{queue.prefix}:cleanup:scheduled:{session_id}"
    redis_client.delete(dedupe_key)

    # Simulate an expired worker lease.
    redis_client.zadd(queue.processing_key, {job_id: 0})

    recovered_claim = queue.claim_due()

    assert recovered_claim is not None
    assert recovered_claim["job_id"] == job_id
    assert redis_client.get(dedupe_key) == job_id


def test_missing_payload_removes_expired_processing_entry(
    queue,
    redis_client,
):
    """Remove stale queue entries when an expired job payload is missing."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    first_claim = queue.claim_due()
    assert first_claim is not None

    # Simulate a missing job payload and an expired lease.
    redis_client.delete(f"{queue.job_prefix}{job_id}")
    redis_client.zadd(queue.processing_key, {job_id: 0})

    result = queue.claim_due()

    assert result is None
    assert redis_client.zscore(queue.processing_key, job_id) is None
    assert redis_client.zscore(queue.queue_key, job_id) is None


def test_explicit_end_expedites_inactivity_job(queue, redis_client):
    """An explicit end request should expedite a delayed inactivity job."""
    session_id = "12345678-1234-5678-1234-567812345678"

    job_id = queue.enqueue(
        session_id,
        reason="inactivity-timeout",
        delay_seconds=3600,
    )

    queue.enqueue(session_id, reason="explicit-end-session")

    raw = redis_client.get(f"{queue.job_prefix}{job_id}")
    job = json.loads(raw)

    assert job["reason"] == "explicit-end-session"
    assert redis_client.zscore(queue.queue_key, job_id) <= time.time()


def test_expedite_does_not_requeue_processing_job(queue, redis_client):
    """Expediting a claimed job must not make it available to another worker."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id, reason="inactivity-timeout")

    claimed = queue.claim_due()
    assert claimed is not None

    queue.enqueue(session_id, reason="explicit-end-session")

    assert redis_client.zscore(queue.queue_key, job_id) is None
    assert redis_client.zscore(queue.processing_key, job_id) is not None


def test_lease_recovery_preserves_newer_dedupe_entry(queue, redis_client):
    """Lease recovery must not overwrite a newer deduplication entry."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    claimed = queue.claim_due()
    assert claimed is not None

    dedupe_key = f"{queue.prefix}:cleanup:scheduled:{session_id}"
    newer_job_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    redis_client.set(dedupe_key, newer_job_id)

    redis_client.zadd(queue.processing_key, {job_id: 0})
    recovered = queue.claim_due()

    assert recovered is not None
    assert recovered["job_id"] == job_id
    assert redis_client.get(dedupe_key) == newer_job_id


def test_claim_refreshes_dedupe_ttl(queue, redis_client):
    """Claiming a job should refresh its matching deduplication TTL."""
    session_id = "12345678-1234-5678-1234-567812345678"
    job_id = queue.enqueue(session_id)

    dedupe_key = f"{queue.prefix}:cleanup:scheduled:{session_id}"
    redis_client.expire(dedupe_key, 1)

    claimed = queue.claim_due()

    assert claimed is not None
    assert claimed["job_id"] == job_id
    assert redis_client.ttl(dedupe_key) > 1


def test_retry_refreshes_dedupe_ttl(queue, redis_client):
    """Retrying a job should refresh its matching deduplication TTL."""
    session_id = "12345678-1234-5678-1234-567812345678"
    queue.enqueue(session_id)

    claimed = queue.claim_due()
    assert claimed is not None

    dedupe_key = f"{queue.prefix}:cleanup:scheduled:{session_id}"
    redis_client.expire(dedupe_key, 1)

    assert queue.retry(claimed, delay_seconds=0) is True
    assert redis_client.ttl(dedupe_key) > 1
