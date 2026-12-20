
"""Tests for the session-isolated semantic cache."""

from unittest.mock import MagicMock

import fakeredis
import pytest

from backend import semantic_cache
from backend.semantic_cache import SemanticCache


SESSION_A = "12345678-1234-5678-1234-567812345678"
SESSION_B = "87654321-4321-8765-4321-876543218765"


@pytest.fixture(name="redis_client")
def redis_client_fixture():
    """Create an isolated fake Redis client."""
    return fakeredis.FakeRedis(decode_responses=True)

@pytest.fixture(name="embedder")
def embedder_fixture():
    """Create a deterministic fake embedding model."""
    model = MagicMock()
    model.embed_query.side_effect = lambda text: {
        "what is rag": [1.0, 0.0, 0.0],
        "explain rag": [0.99, 0.01, 0.0],
        "what is python": [0.0, 1.0, 0.0],
        "another question": [0.0, 0.0, 1.0],
    }.get(text, [0.0, 0.0, 1.0])

    return model


@pytest.fixture(name="cache")
def cache_fixture(redis_client, embedder, monkeypatch):
    """Create a semantic cache with isolated test settings."""
    monkeypatch.setattr(
        semantic_cache,
        "get_settings",
        lambda: MagicMock(
            redis_key_prefix="test",
            semantic_cache_enabled=True,
            semantic_cache_ttl_seconds=3600,
            semantic_cache_similarity_threshold=0.90,
            semantic_cache_max_entries_per_session=3,
            embedding_model="test-model",
            session_registry_retention_seconds=86400,
        ),
    )

    return SemanticCache(redis_client, embedder=embedder)


def test_store_and_lookup_returns_cached_response(cache):
    """Verify a stored response can be retrieved by a similar question."""
    response = {
        "answer": "RAG combines retrieval and generation.",
        "sources": ["document-1"],
        "citations": ["citation-1"],
        "graph": {"entities": ["RAG"]},
    }

    cache.store(SESSION_A, "What is RAG?", response)

    result = cache.lookup(SESSION_A, "Explain RAG")

    assert result == response


def test_cache_is_isolated_between_sessions(cache):
    """Verify cached responses cannot cross session boundaries."""
    response = {"answer": "Private session answer"}

    cache.store(SESSION_A, "What is RAG?", response)

    assert cache.lookup(SESSION_A, "What is RAG?") == response
    assert cache.lookup(SESSION_B, "What is RAG?") is None


def test_different_question_does_not_match(cache):
    """Verify unrelated questions do not retrieve cached responses."""
    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "RAG answer"},
    )

    assert cache.lookup(SESSION_A, "What is Python?") is None


def test_corpus_version_must_match(cache):
    """Verify responses from an older corpus version are rejected."""
    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Old corpus answer"},
        corpus_version="v1",
    )

    assert (
        cache.lookup(
            SESSION_A,
            "What is RAG?",
            corpus_version="v2",
        )
        is None
    )


def test_matching_corpus_version_returns_response(cache):
    """Verify matching corpus versions return cached responses."""
    response = {"answer": "Current corpus answer"}

    cache.store(
        SESSION_A,
        "What is RAG?",
        response,
        corpus_version="v1",
    )

    assert (
        cache.lookup(
            SESSION_A,
            "What is RAG?",
            corpus_version="v1",
        )
        == response
    )


def test_store_rejects_non_dictionary_response(cache):
    """Verify storing a non-dictionary response raises TypeError."""
    with pytest.raises(TypeError, match="dictionary"):
        cache.store(SESSION_A, "What is RAG?", "not a dictionary")


def test_store_rejects_invalid_session_id(cache):
    """Verify storing with an invalid session ID raises ValueError."""
    with pytest.raises(ValueError, match="session ID"):
        cache.store("invalid-session", "What is RAG?", {"answer": "test"})


def test_lookup_rejects_invalid_session_id(cache):
    """Verify lookup with an invalid session ID raises ValueError."""
    with pytest.raises(ValueError, match="session ID"):
        cache.lookup("invalid-session", "What is RAG?")


def test_invalidate_session_removes_all_entries(cache, redis_client):
    """Verify invalidation removes every entry belonging to one session."""
    cache.store(SESSION_A, "What is RAG?", {"answer": "A"})
    cache.store(SESSION_A, "Explain RAG", {"answer": "B"})

    deleted = cache.invalidate_session(SESSION_A)

    index_key = getattr(cache, "_index_key")(SESSION_A)

    assert deleted == 2
    assert redis_client.exists(index_key) == 0
    assert cache.lookup(SESSION_A, "What is RAG?") is None


def test_invalidate_session_does_not_affect_another_session(cache):
    """Verify invalidating one session preserves another session's entries."""
    response_a = {"answer": "A"}
    response_b = {"answer": "B"}

    cache.store(SESSION_A, "What is RAG?", response_a)
    cache.store(SESSION_B, "What is RAG?", response_b)

    cache.invalidate_session(SESSION_A)

    assert cache.lookup(SESSION_A, "What is RAG?") is None
    assert cache.lookup(SESSION_B, "What is RAG?") == response_b


def test_maximum_entries_per_session_is_enforced(cache, redis_client):
    """Verify the configured maximum cache entries per session is enforced."""
    cache.store(SESSION_A, "What is RAG?", {"answer": "A"})
    cache.store(SESSION_A, "Explain RAG", {"answer": "B"})
    cache.store(SESSION_A, "Another question", {"answer": "C"})
    cache.store(SESSION_A, "Fourth question", {"answer": "D"})

    index_key = getattr(cache, "_index_key")(SESSION_A)

    assert redis_client.zcard(index_key) == 3


def test_disabled_cache_does_not_store_or_lookup(cache, redis_client):
    """Verify a disabled cache neither stores nor retrieves responses."""
    cache.settings.semantic_cache_enabled = False

    result = cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "test"},
    )

    index_key = getattr(cache, "_index_key")(SESSION_A)

    assert result is None
    assert cache.lookup(SESSION_A, "What is RAG?") is None
    assert redis_client.zcard(index_key) == 0


def test_empty_question_is_not_cached(cache):
    """Verify empty or whitespace-only questions are ignored."""
    assert cache.store(SESSION_A, "   ", {"answer": "test"}) is None
    assert cache.lookup(SESSION_A, "   ") is None


def test_cosine_similarity_handles_invalid_vectors():
    """Verify cosine similarity rejects invalid or incompatible vectors."""
    cosine = getattr(SemanticCache, "_cosine")

    assert cosine([], []) == -1.0
    assert cosine([1.0], [1.0, 2.0]) == -1.0
    assert cosine([0.0], [0.0]) == -1.0


def test_expired_entry_is_removed_from_index(cache, redis_client):
    """Verify missing cache entries are removed from the Redis index."""
    cache.store(SESSION_A, "What is RAG?", {"answer": "test"})

    index_key = getattr(cache, "_index_key")(SESSION_A)
    cache_id = redis_client.zrange(index_key, 0, -1)[0]
    entry_key = getattr(cache, "_entry_key")(SESSION_A, cache_id)

    redis_client.delete(entry_key)

    assert cache.lookup(SESSION_A, "What is RAG?") is None
    assert redis_client.zcard(index_key) == 0

# pylint: disable=protected-access
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("WHAT IS RAG?", "what is rag"),
        ("  What   is   RAG?  ", "what is rag"),
        ("What-is-RAG!", "what is rag"),
        ("Academic, Education.", "academic education"),
    ],
)
def test_normalize_question(question, expected):
    """Verify question normalization handles case, punctuation and whitespace."""
    assert SemanticCache._normalize_question(question) == expected

# pylint: disable=protected-access
def test_embed_uses_normalized_question(cache, embedder):
    """Verify embeddings are generated from normalized question text."""
    cache._embed("  WHAT, IS   RAG?! ")

    embedder.embed_query.assert_called_once_with("what is rag")


def test_corrupted_entry_is_removed_safely(cache, redis_client):
    """Verify corrupted Redis entries are deleted during cache lookup."""
    index_key = getattr(cache, "_index_key")(SESSION_A)
    cache_id = "corrupted-entry"
    entry_key = getattr(cache, "_entry_key")(SESSION_A, cache_id)

    redis_client.set(entry_key, "{invalid-json")
    redis_client.zadd(index_key, {cache_id: 1})

    result = cache.lookup(SESSION_A, "What is RAG?")

    assert result is None
    assert redis_client.exists(entry_key) == 0
    assert redis_client.zcard(index_key) == 0

def test_expired_cache_entry_is_not_returned(cache, redis_client):
    """Verify Redis TTL expiration prevents retrieval of cached responses."""
    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Expired answer"},
    )

    index_key = cache._index_key(SESSION_A)
    cache_id = redis_client.zrange(index_key, 0, -1)[0]
    entry_key = cache._entry_key(SESSION_A, cache_id)

    redis_client.delete(entry_key)

    assert cache.lookup(SESSION_A, "What is RAG?") is None
    assert redis_client.zcard(index_key) == 0

# pylint: disable=protected-access
def test_oldest_cache_entry_is_removed_when_limit_exceeded(cache, redis_client):
    """Verify exceeding the cache limit removes the oldest entry."""
    cache.store(SESSION_A, "What is RAG?", {"answer": "A"})
    cache.store(SESSION_A, "Explain RAG", {"answer": "B"})
    cache.store(SESSION_A, "Another question", {"answer": "C"})

    index_key = cache._index_key(SESSION_A)
    oldest_id = redis_client.zrange(index_key, 0, 0)[0]
    oldest_key = cache._entry_key(SESSION_A, oldest_id)

    cache.store(SESSION_A, "Fourth question", {"answer": "D"})

    assert redis_client.zcard(index_key) == 3
    assert redis_client.exists(oldest_key) == 0

def _create_session_record(
    redis_client,
    cache,
    session_id,
    cleanup_pending=False,
):
    """Create the Redis session record required for corpus activation."""
    session = {
        "session_id": session_id,
        "corpus_generation": "legacy",
        "cleanup_pending": cleanup_pending,
    }

    redis_client.set(
        cache._session_key(session_id),
        semantic_cache.json.dumps(session),
        ex=3600,
    )


def test_activate_corpus_generation_persists_generation(
    cache,
    redis_client,
):
    """Verify activation persists the new generation and advances version."""
    _create_session_record(redis_client, cache, SESSION_A)

    version = cache.activate_corpus_generation(
        SESSION_A,
        "generation-001",
    )

    session = redis_client.get(cache._session_key(SESSION_A))
    session = semantic_cache.json.loads(session)

    assert version == "1"
    assert session["corpus_generation"] == "generation-001"
    assert cache.get_corpus_version(SESSION_A) == "1"


def test_activate_corpus_generation_increments_existing_version(
    cache,
    redis_client,
):
    """Verify activation increments an existing corpus version."""
    _create_session_record(redis_client, cache, SESSION_A)

    redis_client.set(
        cache._corpus_version_key(SESSION_A),
        "7",
    )

    version = cache.activate_corpus_generation(
        SESSION_A,
        "generation-002",
    )

    assert version == "8"
    assert cache.get_corpus_version(SESSION_A) == "8"


def test_activate_corpus_generation_invalidates_old_cache_entries(
    cache,
    redis_client,
):
    """Verify activation removes old semantic entries and their index."""
    _create_session_record(redis_client, cache, SESSION_A)

    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Old answer"},
    )
    cache.store(
        SESSION_A,
        "Explain RAG",
        {"answer": "Another old answer"},
    )

    index_key = cache._index_key(SESSION_A)
    cache_ids = redis_client.zrange(index_key, 0, -1)
    entry_keys = [
        cache._entry_key(SESSION_A, cache_id)
        for cache_id in cache_ids
    ]

    assert len(cache_ids) == 2

    cache.activate_corpus_generation(
        SESSION_A,
        "generation-003",
    )

    assert redis_client.exists(index_key) == 0
    assert all(
        redis_client.exists(entry_key) == 0
        for entry_key in entry_keys
    )


def test_activate_corpus_generation_preserves_other_session(
    cache,
    redis_client,
):
    """Verify activation does not affect another session's cache."""
    _create_session_record(redis_client, cache, SESSION_A)
    _create_session_record(redis_client, cache, SESSION_B)

    response_a = {"answer": "Session A answer"}
    response_b = {"answer": "Session B answer"}

    cache.store(SESSION_A, "What is RAG?", response_a)
    cache.store(SESSION_B, "What is RAG?", response_b)

    cache.activate_corpus_generation(
        SESSION_A,
        "generation-004",
    )

    assert cache.lookup(SESSION_A, "What is RAG?") is None
    assert cache.lookup(SESSION_B, "What is RAG?") == response_b


def test_activate_corpus_generation_rejects_missing_session(cache):
    """Verify activation fails when the Redis session does not exist."""
    with pytest.raises(RuntimeError, match="session does not exist"):
        cache.activate_corpus_generation(
            SESSION_A,
            "generation-005",
        )


def test_activate_corpus_generation_rejects_cleanup_pending_session(
    cache,
    redis_client,
):
    """Verify activation cannot modify a session pending cleanup."""
    _create_session_record(
        redis_client,
        cache,
        SESSION_A,
        cleanup_pending=True,
    )

    with pytest.raises(RuntimeError, match="cleanup is pending"):
        cache.activate_corpus_generation(
            SESSION_A,
            "generation-006",
        )

    session = semantic_cache.json.loads(
        redis_client.get(cache._session_key(SESSION_A))
    )

    assert session["corpus_generation"] == "legacy"
    assert cache.get_corpus_version(SESSION_A) == "0"


def test_activate_corpus_generation_rejects_invalid_session_metadata(
    cache,
    redis_client,
):
    """Verify activation rejects malformed persisted session JSON."""
    redis_client.set(
        cache._session_key(SESSION_A),
        "{invalid-json",
    )

    with pytest.raises(ValueError, match="invalid Redis session metadata"):
        cache.activate_corpus_generation(
            SESSION_A,
            "generation-007",
        )

    assert cache.get_corpus_version(SESSION_A) == "0"


def test_activate_corpus_generation_rejects_invalid_stored_version(
    cache,
    redis_client,
):
    """Verify invalid stored versions are rejected before activation."""
    _create_session_record(redis_client, cache, SESSION_A)

    redis_client.set(
        cache._corpus_version_key(SESSION_A),
        "invalid-version",
    )

    with pytest.raises(ValueError, match="invalid stored corpus version"):
        cache.activate_corpus_generation(
            SESSION_A,
            "generation-008",
        )

    session = semantic_cache.json.loads(
        redis_client.get(cache._session_key(SESSION_A))
    )

    assert session["corpus_generation"] == "legacy"
    assert cache.get_corpus_version(SESSION_A) == "invalid-version"


@pytest.mark.parametrize(
    "generation_id",
    ["", "   ", "x" * 129, None],
)
def test_activate_corpus_generation_rejects_invalid_generation(
    cache,
    generation_id,
):
    """Verify invalid generation identifiers are rejected."""
    with pytest.raises(ValueError, match="generation_id"):
        cache.activate_corpus_generation(
            SESSION_A,
            generation_id,
        )


def test_update_response_merges_evaluations_into_existing_entry(
    cache,
    redis_client,
):
    """Verify evaluation fields update the existing cached response."""
    original = {
        "answer": "RAG combines retrieval and generation.",
        "sources": ["document-1"],
    }
    cache_id = cache.store(
        SESSION_A,
        "What is RAG?",
        original,
        corpus_version="v1",
    )

    updated = cache.update_response(
        SESSION_A,
        "  WHAT IS RAG? ",
        {"evaluations": {"faithfulness": 0.95}},
        corpus_version="v1",
    )

    result = cache.lookup(
        SESSION_A,
        "What is RAG?",
        corpus_version="v1",
    )

    assert updated is True
    assert result["answer"] == original["answer"]
    assert result["sources"] == original["sources"]
    assert result["evaluations"] == {"faithfulness": 0.95}

    index_key = cache._index_key(SESSION_A)
    assert redis_client.zcard(index_key) == 1
    assert redis_client.zrange(index_key, 0, -1) == [cache_id]


@pytest.mark.parametrize(
    ("session_id", "question", "corpus_version"),
    [
        (SESSION_B, "What is RAG?", "v1"),
        (SESSION_A, "What is Python?", "v1"),
        (SESSION_A, "What is RAG?", "v2"),
    ],
)
def test_update_response_rejects_nonmatching_entry(
    cache,
    session_id,
    question,
    corpus_version,
):
    """Verify updates cannot cross session, question or corpus boundaries."""
    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Original answer"},
        corpus_version="v1",
    )

    updated = cache.update_response(
        session_id,
        question,
        {"evaluations": {"faithfulness": 0.95}},
        corpus_version=corpus_version,
    )

    result = cache.lookup(
        SESSION_A,
        "What is RAG?",
        corpus_version="v1",
    )

    assert updated is False
    assert "evaluations" not in result


def test_update_response_preserves_original_ttl(
    cache,
    redis_client,
):
    """Verify updating a cache entry does not extend its expiration."""
    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Original answer"},
    )

    index_key = cache._index_key(SESSION_A)
    cache_id = redis_client.zrange(index_key, 0, -1)[0]
    entry_key = cache._entry_key(SESSION_A, cache_id)

    redis_client.expire(entry_key, 120)
    ttl_before = redis_client.ttl(entry_key)

    updated = cache.update_response(
        SESSION_A,
        "What is RAG?",
        {"evaluation": {"faithfulness": 0.95}},
    )

    ttl_after = redis_client.ttl(entry_key)

    assert updated is True
    assert 0 < ttl_after <= ttl_before


def test_update_response_does_not_recreate_expired_entry(
    cache,
    redis_client,
):
    """Verify an expired cache entry cannot be recreated by an update."""
    cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Original answer"},
    )

    index_key = cache._index_key(SESSION_A)
    cache_id = redis_client.zrange(index_key, 0, -1)[0]
    entry_key = cache._entry_key(SESSION_A, cache_id)

    redis_client.delete(entry_key)

    updated = cache.update_response(
        SESSION_A,
        "What is RAG?",
        {"evaluation": {"faithfulness": 0.95}},
    )

    assert updated is False
    assert redis_client.exists(entry_key) == 0



def test_store_succeeds_when_trim_fails(
    cache,
    redis_client,
    monkeypatch,
):
    """Verify trimming failure does not invalidate successful storage."""

    def fail_trim(session_id, index_key):
        """Simulate a Redis trimming failure."""
        del session_id, index_key
        raise RuntimeError("Simulated trimming failure")

    monkeypatch.setattr(cache, "_trim_cache", fail_trim)

    cache_id = cache.store(
        SESSION_A,
        "What is RAG?",
        {"answer": "Stored answer"},
    )

    assert cache_id is not None

    entry_key = cache._entry_key(SESSION_A, cache_id)
    stored = semantic_cache.json.loads(
        redis_client.get(entry_key)
    )

    assert stored["response"]["answer"] == "Stored answer"
