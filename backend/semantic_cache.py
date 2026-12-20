
"""
Session-isolated semantic cache for complete RAG response packages.

Uses sentence-transformers embeddings for semantic similarity and Redis
for persistence. Compatible with standard Redis and Upstash Redis.
"""

import json
import logging
import math
import re
import time
from functools import lru_cache
from uuid import UUID, uuid4

from backend.config import get_settings
from backend.redis_client import RedisClient

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    """Load and cache the sentence-transformers embedding model."""
    # Keep the heavyweight embedding model import lazy.
    # pylint: disable=import-outside-toplevel
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, token=False)


class SemanticCache:
    """Cache answers, sources, citations and graph payloads per session."""

    _ACTIVATE_CORPUS_SCRIPT = """
    local raw = redis.call('GET', KEYS[1])

    if not raw then
        return {-1, ''}
    end

    local decode_ok, current = pcall(cjson.decode, raw)

    if not decode_ok or type(current) ~= 'table' then
        return {-2, ''}
    end

    if current['cleanup_pending'] then
        return {0, ''}
    end

    -- Validate the index and version before making any changes.
    local cache_ids = redis.call('ZRANGE', KEYS[2], 0, -1)
    local raw_version = redis.call('GET', KEYS[3])

    if raw_version and not string.match(raw_version, '^%d+$') then
        return {-3, ''}
    end

    -- Advance the version before deleting entries. If INCR fails,
    -- no cache entries or session metadata have been modified.
    local new_version = redis.call('INCR', KEYS[3])

    -- Remove all semantic entries belonging to the previous corpus.
    for _, cache_id in ipairs(cache_ids) do
        local entry_key = ARGV[1] .. cache_id
        redis.call('DEL', entry_key)
    end

    redis.call('DEL', KEYS[2])

    -- Preserve the existing session TTL.
    current['corpus_generation'] = ARGV[2]

    redis.call(
        'SET',
        KEYS[1],
        cjson.encode(current),
        'KEEPTTL'
    )

    redis.call('EXPIRE', KEYS[3], tonumber(ARGV[3]))

    return {1, tostring(new_version)}
    """

    _UPDATE_CACHE_ENTRY_SCRIPT = """
    if redis.call('EXISTS', KEYS[1]) == 0 then
        return 0
    end

    redis.call(
        'SET',
        KEYS[1],
        ARGV[1],
        'KEEPTTL'
    )

    return 1
    """

    def __init__(self, redis_client, embedder=None) -> None:
        """Initialize the session-isolated semantic cache."""
        self.redis = RedisClient.get_client(redis_client)

        self.settings = get_settings()
        self.prefix = self.settings.redis_key_prefix
        self.embedder = embedder

    # -----------------------------------------------------------------
    # Validation and normalization
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Validate and normalize a session UUID."""
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    @staticmethod
    def _validate_question(question: str) -> str:
        """Validate and trim a question."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        return question.strip()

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
    def _normalize_question(question: str) -> str:
        """Normalize question text before comparison."""
        question = question.lower().strip()
        question = re.sub(r"[^\w\s]", " ", question)
        question = re.sub(r"\s+", " ", question)

        return question.strip()

    @staticmethod
    def _decode(value):
        """Decode Redis bytes into a string."""
        if isinstance(value, bytes):
            return value.decode("utf-8")

        return value

    # -----------------------------------------------------------------
    # Embeddings and similarity
    # -----------------------------------------------------------------

    def _embed(self, question: str) -> list[float]:
        """Generate an embedding from normalized question text."""
        normalized_question = self._normalize_question(question)

        if self.embedder is not None:
            vector = self.embedder.embed_query(normalized_question)
        else:
            vector = _load_model(
                self.settings.embedding_model
            ).encode(
                normalized_question,
                normalize_embeddings=True,
            ).tolist()

        result = [float(value) for value in vector]

        if not result or not all(math.isfinite(value) for value in result):
            raise ValueError(
                "Embedding must contain finite numeric values."
            )

        return result

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(a) != len(b) or not a:
            return -1.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if not norm_a or not norm_b:
            return -1.0

        return dot / (norm_a * norm_b)

    # -----------------------------------------------------------------
    # Redis keys and corpus version
    # -----------------------------------------------------------------

    def _index_key(self, session_id: str) -> str:
        """Return the session's semantic cache index key."""
        return f"{self.prefix}:semantic:index:{session_id}"

    def _entry_key(self, session_id: str, cache_id: str) -> str:
        """Return an individual semantic cache entry key."""
        return f"{self.prefix}:semantic:item:{session_id}:{cache_id}"

    def _corpus_version_key(self, session_id: str) -> str:
        """Return the session's corpus generation key."""
        return f"{self.prefix}:semantic:corpus-version:{session_id}"

    def _session_key(self, session_id: str) -> str:
        """Return the Redis session metadata key."""
        return f"{self.prefix}:session:{session_id}"

    def get_corpus_version(self, session_id: str) -> str:
        """Return the current corpus generation for one session."""
        session_id = self._validate_session_id(session_id)

        value = self.redis.get(
            self._corpus_version_key(session_id)
        )

        if value is None:
            return "0"

        return str(self._decode(value))

    def activate_corpus_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> str:
        """Atomically invalidate cache and persist the active generation.

        The Redis operation advances the corpus version, deletes previous
        semantic cache entries, and updates the session's generation field.

        The session record's existing TTL is preserved.

        Raises:
            RuntimeError: If the session is missing or cleanup is pending.
            ValueError: If the session metadata or corpus version is invalid.
        """
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)

        version_ttl = max(
            self.settings.semantic_cache_ttl_seconds * 2,
            self.settings.session_registry_retention_seconds,
        )

        result = self.redis.eval(
            self._ACTIVATE_CORPUS_SCRIPT,
            3,
            self._session_key(session_id),
            self._index_key(session_id),
            self._corpus_version_key(session_id),
            f"{self.prefix}:semantic:item:{session_id}:",
            generation_id,
            version_ttl,
        )

        status = int(result[0])
        version = self._decode(result[1])

        if status == -1:
            raise RuntimeError(
                "Cannot activate corpus: session does not exist in Redis."
            )

        if status == 0:
            raise RuntimeError(
                "Cannot activate corpus: session cleanup is pending."
            )

        if status == -2:
            raise ValueError(
                "Cannot activate corpus: invalid Redis session metadata."
            )

        if status == -3:
            raise ValueError(
                "Cannot activate corpus: invalid stored corpus version."
            )

        if status != 1 or not version:
            raise RuntimeError(
                "Corpus activation failed unexpectedly."
            )

        logger.info(
            "Activated corpus generation: session=%s, generation=%s, "
            "version=%s",
            session_id,
            generation_id,
            version,
        )

        return str(version)

    # -----------------------------------------------------------------
    # Cache lookup
    # -----------------------------------------------------------------

    def _score_cache_entry(
        self,
        raw: str | bytes,
        query_vector: list[float],
        corpus_version: str,
    ) -> tuple[float, dict] | None:
        """Validate a cached entry and return its score and response."""
        item = json.loads(self._decode(raw))

        if item.get("corpus_version") != corpus_version:
            return None

        embedding = item["embedding"]
        response = item["response"]

        if not isinstance(embedding, list):
            raise ValueError("Invalid cached embedding.")

        if not isinstance(response, dict):
            raise ValueError("Invalid cached response.")

        return self._cosine(query_vector, embedding), response

    # pylint: disable=too-many-locals
    def _find_best_response(
        self,
        session_id: str,
        query_vector: list[float],
        corpus_version: str,
    ) -> dict | None:
        """Find the highest-scoring valid response in one session."""
        index_key = self._index_key(session_id)
        best_score = -1.0
        best_payload = None
        entries_checked = 0
        threshold = self.settings.semantic_cache_similarity_threshold

        for raw_cache_id in self.redis.zrevrange(index_key, 0, -1):
            cache_id = self._decode(raw_cache_id)
            entry_key = self._entry_key(session_id, cache_id)
            raw = self.redis.get(entry_key)

            if raw is None:
                self.redis.zrem(index_key, cache_id)
                continue

            try:
                result = self._score_cache_entry(
                    raw,
                    query_vector,
                    corpus_version,
                )

                if result is None:
                    logger.info(
                        "Semantic cache entry skipped: corpus version mismatch."
                    )
                    continue

                score, response = result
                entries_checked += 1

                logger.info(
                    "Semantic cache candidate: score=%.4f, threshold=%.4f",
                    score,
                    threshold,
                )

                if score > best_score:
                    best_score = score
                    best_payload = response

            except (ValueError, TypeError, KeyError):
                logger.warning(
                    "Removing invalid semantic cache entry %s",
                    cache_id,
                )
                self.redis.delete(entry_key)
                self.redis.zrem(index_key, cache_id)

        if best_payload is not None and best_score >= threshold:
            logger.info(
                "Semantic cache HIT: score=%.4f, threshold=%.4f",
                best_score,
                threshold,
            )
            return best_payload

        logger.info(
            "Semantic cache MISS: entries_checked=%d, "
            "best_score=%.4f, threshold=%.4f",
            entries_checked,
            best_score,
            threshold,
        )

        return None

    def lookup(
        self,
        session_id: str,
        question: str,
        corpus_version: str = "default",
    ) -> dict | None:
        """Find a semantically similar response within the session."""
        session_id = self._validate_session_id(session_id)
        question = self._validate_question(question)

        if not self.settings.semantic_cache_enabled or not question:
            return None

        if not isinstance(corpus_version, str) or not corpus_version:
            raise ValueError("corpus_version must be a non-empty string.")

        query_vector = self._embed(question)

        return self._find_best_response(
            session_id,
            query_vector,
            corpus_version,
        )

    # -----------------------------------------------------------------
    # Cache storage
    # -----------------------------------------------------------------

    def _trim_cache(self, session_id: str, index_key: str) -> None:
        """Remove the oldest entries exceeding the per-session limit."""
        maximum = self.settings.semantic_cache_max_entries_per_session
        excess = self.redis.zcard(index_key) - maximum

        if excess <= 0:
            return

        old_ids = self.redis.zrange(index_key, 0, excess - 1)

        if not old_ids:
            return

        pipe = self.redis.pipeline(transaction=True)

        for raw_id in old_ids:
            old_id = self._decode(raw_id)
            pipe.delete(self._entry_key(session_id, old_id))

        pipe.zrem(index_key, *old_ids)
        pipe.execute()

    def store(
        self,
        session_id: str,
        question: str,
        response: dict,
        corpus_version: str = "default",
    ) -> str | None:
        """Store a complete RAG response under the specified session."""
        session_id = self._validate_session_id(session_id)
        question = self._validate_question(question)

        if not self.settings.semantic_cache_enabled or not question:
            return None

        if not isinstance(response, dict):
            raise TypeError("Cached response must be a dictionary.")

        if not isinstance(corpus_version, str) or not corpus_version:
            raise ValueError("corpus_version must be a non-empty string.")

        cache_id = str(uuid4())

        item = {
            "question": question,
            "embedding": self._embed(question),
            "corpus_version": corpus_version,
            "response": response,
        }

        ttl = self.settings.semantic_cache_ttl_seconds
        index_key = self._index_key(session_id)
        entry_key = self._entry_key(session_id, cache_id)

        pipe = self.redis.pipeline(transaction=True)

        pipe.set(
            entry_key,
            json.dumps(
                item,
                ensure_ascii=False,
                allow_nan=False,
            ),
            ex=ttl,
        )

        pipe.zadd(index_key, {cache_id: time.time()})
        pipe.expire(index_key, ttl)
        pipe.execute()

        # The entry and index are already stored successfully. Trimming
        # is maintenance and must not turn a successful store into a
        # reported storage failure.
        try:
            self._trim_cache(session_id, index_key)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception(
                "Semantic cache entry was stored, but trimming failed: "
                "session=%s, cache_id=%s",
                session_id,
                cache_id,
            )

        logger.info(
            "Stored semantic cache entry: session=%s, cache_id=%s",
            session_id,
            cache_id,
        )

        return cache_id

    # -----------------------------------------------------------------
    # Update existing cache response
    # -----------------------------------------------------------------

    def _find_exact_cache_entry(
        self,
        session_id: str,
        question: str,
        corpus_version: str,
    ) -> tuple[str, str, dict] | None:
        """Find the newest cache entry matching the exact normalized question."""
        index_key = self._index_key(session_id)
        normalized_question = self._normalize_question(question)

        for raw_cache_id in self.redis.zrevrange(index_key, 0, -1):
            cache_id = self._decode(raw_cache_id)
            entry_key = self._entry_key(session_id, cache_id)
            raw = self.redis.get(entry_key)

            if raw is None:
                self.redis.zrem(index_key, cache_id)
                continue

            try:
                item = json.loads(self._decode(raw))

                if not isinstance(item, dict):
                    continue

                if item.get("corpus_version") != corpus_version:
                    continue

                cached_question = item.get("question")

                if not isinstance(cached_question, str):
                    continue

                if (
                    self._normalize_question(cached_question)
                    != normalized_question
                ):
                    continue

                return cache_id, entry_key, item

            except (ValueError, TypeError, KeyError):
                logger.warning(
                    "Unable to read semantic cache entry %s",
                    cache_id,
                )

        return None

    def _save_cache_response(
        self,
        cache_id: str,
        entry_key: str,
        item: dict,
        updates: dict,
    ) -> bool:
        """Merge response updates while preserving the existing entry TTL."""
        response = item.get("response")

        if not isinstance(response, dict):
            logger.warning(
                "Invalid response in semantic cache entry %s",
                cache_id,
            )
            return False

        try:
            response.update(updates)
            item["response"] = response

            serialized_item = json.dumps(
                item,
                ensure_ascii=False,
                allow_nan=False,
            )

            return self._write_cache_entry(
                cache_id,
                entry_key,
                serialized_item,
            )

        except (ValueError, TypeError):
            logger.exception(
                "Unable to serialize semantic cache entry %s",
                cache_id,
            )
            return False

    def _write_cache_entry(
        self,
        cache_id: str,
        entry_key: str,
        serialized_item: str,
    ) -> bool:
        """Atomically update an existing entry without changing its TTL."""
        updated = self.redis.eval(
            self._UPDATE_CACHE_ENTRY_SCRIPT,
            1,
            entry_key,
            serialized_item,
        )

        if not int(updated):
            logger.info(
                "Semantic cache entry expired before update: %s",
                cache_id,
            )
            return False

        logger.info(
            "Updated existing semantic cache response: %s",
            cache_id,
        )

        return True

    def update_response(
        self,
        session_id: str,
        question: str,
        updates: dict,
        corpus_version: str = "default",
    ) -> bool:
        """
        Update fields in an existing exact-question cache entry.

        Preserves the original cache ID, question, embedding, corpus version,
        sorted-set index and Redis TTL.

        Does not create another cache entry.
        """
        session_id = self._validate_session_id(session_id)
        question = self._validate_question(question)

        if not self.settings.semantic_cache_enabled or not question:
            return False

        if not isinstance(updates, dict):
            raise TypeError(
                "Cache response updates must be a dictionary."
            )

        if not isinstance(corpus_version, str) or not corpus_version:
            raise ValueError(
                "corpus_version must be a non-empty string."
            )

        if not updates:
            return False

        entry = self._find_exact_cache_entry(
            session_id,
            question,
            corpus_version,
        )

        if entry is None:
            logger.info(
                "No exact semantic cache entry found for response update."
            )
            return False

        cache_id, entry_key, item = entry

        return self._save_cache_response(
            cache_id,
            entry_key,
            item,
            updates,
        )

    # -----------------------------------------------------------------
    # Cache invalidation
    # -----------------------------------------------------------------

    def invalidate_session(self, session_id: str) -> int:
        """Delete all semantic cache entries owned by one session."""
        session_id = self._validate_session_id(session_id)
        index_key = self._index_key(session_id)

        cache_ids = self.redis.zrange(index_key, 0, -1)

        pipe = self.redis.pipeline(transaction=True)

        for raw_id in cache_ids:
            cache_id = self._decode(raw_id)
            pipe.delete(self._entry_key(session_id, cache_id))

        pipe.delete(index_key)

        results = pipe.execute()

        return sum(int(value) for value in results[:-1])

    def invalidate_session_corpus(self, session_id: str) -> int:
        """
        Invalidate answers and advance the session's corpus generation.

        The generation prevents an in-flight RAG request from repopulating
        the cache with an answer produced from the previous document set.

        This legacy method does not persist an active corpus generation.
        Use activate_corpus_generation() for corpus replacement.
        """
        session_id = self._validate_session_id(session_id)
        index_key = self._index_key(session_id)
        version_key = self._corpus_version_key(session_id)

        cache_ids = self.redis.zrange(index_key, 0, -1)
        pipe = self.redis.pipeline(transaction=True)

        for raw_id in cache_ids:
            cache_id = self._decode(raw_id)
            pipe.delete(self._entry_key(session_id, cache_id))

        pipe.delete(index_key)
        pipe.incr(version_key)

        pipe.expire(
            version_key,
            max(
                self.settings.semantic_cache_ttl_seconds * 2,
                self.settings.session_registry_retention_seconds,
            ),
        )

        results = pipe.execute()

        return sum(
            int(value)
            for value in results[:len(cache_ids)]
        )
