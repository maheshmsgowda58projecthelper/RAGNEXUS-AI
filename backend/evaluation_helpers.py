
"""Shared helpers for API 5 and API 6 chunk-relevance evaluation."""

import hashlib
import json
import logging
import math
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, RLock

from backend.prompts import BATCH_CHUNK_RELEVANCE_PROMPT

logger = logging.getLogger(__name__)

# Each API worker has its own application-level token budget.
# These are conservative estimates, not provider-reported limits.
_CHUNK_EVALUATION_TPM_LIMIT = 3000
_CHUNK_EVALUATION_TPM_RESERVE = 600
_CHUNK_EVALUATION_TPM_BUDGET = (
    _CHUNK_EVALUATION_TPM_LIMIT - _CHUNK_EVALUATION_TPM_RESERVE
)
_CHUNK_EVALUATION_WINDOW_SECONDS = 60.0

# Approximation only; this is not the model's actual tokenizer.
_CHUNK_TOKEN_CHARS_PER_TOKEN = 3.5
_ESTIMATED_OUTPUT_TOKENS_PER_CHUNK = 40
_MINIMUM_ESTIMATED_OUTPUT_TOKENS = 64

_CHUNK_CACHE_MAX_SIZE = 20_000
_CHUNK_CACHE_PROMPT_VERSION = "batch-chunk-relevance-v1"


class _ChunkJudgmentCache:
    """Thread-safe bounded cache for individual chunk judgments."""

    def __init__(self, max_size: int = _CHUNK_CACHE_MAX_SIZE) -> None:
        self.max_size = max_size
        self._entries = OrderedDict()
        self._lock = RLock()

    def get(self, key: tuple) -> dict | None:
        """Return a cached judgment and refresh its LRU position."""
        with self._lock:
            result = self._entries.get(key)

            if result is None:
                return None

            self._entries.move_to_end(key)
            return dict(result)

    def set(self, key: tuple, value: dict) -> None:
        """Store one validated chunk judgment."""
        with self._lock:
            self._entries[key] = dict(value)
            self._entries.move_to_end(key)

            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Clear all cached judgments."""
        with self._lock:
            self._entries.clear()

    def info(self) -> dict:
        """Return cache statistics."""
        with self._lock:
            return {
                "size": len(self._entries),
                "max_size": self.max_size,
            }


# pylint: disable=too-few-public-methods
class _TokenRateLimiter:
    """Thread-safe rolling-window token budget for one API worker."""

    def __init__(
        self,
        token_budget: int = _CHUNK_EVALUATION_TPM_BUDGET,
        window_seconds: float = _CHUNK_EVALUATION_WINDOW_SECONDS,
    ) -> None:
        if (
            not isinstance(token_budget, int)
            or isinstance(token_budget, bool)
            or token_budget <= 0
        ):
            raise ValueError("Token budget must be a positive integer.")

        if window_seconds <= 0:
            raise ValueError("Window duration must be positive.")

        self.token_budget = token_budget
        self.window_seconds = window_seconds
        self._usage = deque()
        self._condition = Condition(RLock())

    def acquire(self, estimated_tokens: int) -> None:
        """Wait until the estimated request fits the rolling token budget."""
        if (
            not isinstance(estimated_tokens, int)
            or isinstance(estimated_tokens, bool)
            or estimated_tokens <= 0
        ):
            raise ValueError(
                "Estimated token usage must be a positive integer."
            )

        if estimated_tokens > self.token_budget:
            raise ValueError(
                "A single chunk-evaluation request exceeds the "
                "configured token budget."
            )

        with self._condition:
            while True:
                now = time.monotonic()
                self._remove_expired_usage(now)

                used_tokens = sum(
                    tokens for _, tokens in self._usage
                )

                if used_tokens + estimated_tokens <= self.token_budget:
                    self._usage.append((now, estimated_tokens))
                    return

                self._wait_for_available_budget(now)

    def _remove_expired_usage(self, now: float) -> None:
        """Remove token usage entries outside the rolling window."""
        while (
            self._usage
            and now - self._usage[0][0] >= self.window_seconds
        ):
            self._usage.popleft()

    def _wait_for_available_budget(self, now: float) -> None:
        """Wait until the oldest usage entry expires."""
        oldest_timestamp = self._usage[0][0]
        wait_seconds = max(
            0.01,
            self.window_seconds - (now - oldest_timestamp),
        )

        logger.info(
            "Chunk-evaluation token budget reached. "
            "Waiting %.2f seconds before the next batch.",
            wait_seconds,
        )

        self._condition.wait(timeout=wait_seconds)


# pylint: enable=too-few-public-methods

_SHARED_CHUNK_JUDGMENT_CACHE = _ChunkJudgmentCache()

# Keep the original limiter name for API 5 compatibility.
_SHARED_CHUNK_RATE_LIMITER = _TokenRateLimiter()

# API 6 has an independent rolling-window budget.
_SHARED_CHUNK_RATE_LIMITER_2 = _TokenRateLimiter()


def clear_shared_chunk_judgment_cache() -> None:
    """Clear the shared per-chunk judgment cache."""
    _SHARED_CHUNK_JUDGMENT_CACHE.clear()


def get_shared_chunk_judgment_cache_info() -> dict:
    """Return shared chunk-judgment cache statistics."""
    return _SHARED_CHUNK_JUDGMENT_CACHE.info()


def _estimate_tokens(text: str) -> int:
    """Estimate tokens conservatively from text length."""
    return max(
        1,
        math.ceil(len(text) / _CHUNK_TOKEN_CHARS_PER_TOKEN),
    )


def _estimate_chunk_batch_tokens(
    question: str,
    batch: list[dict],
) -> int:
    """Estimate input and output tokens for a chunk-evaluation batch."""
    payload = json.dumps(
        batch,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    prompt_text = (
        str(BATCH_CHUNK_RELEVANCE_PROMPT)
        + question
        + payload
    )

    input_tokens = _estimate_tokens(prompt_text)
    output_tokens = max(
        _MINIMUM_ESTIMATED_OUTPUT_TOKENS,
        len(batch) * _ESTIMATED_OUTPUT_TOKENS_PER_CHUNK,
    )

    return input_tokens + output_tokens


def _chunk_cache_key(
    question: str,
    chunk: dict,
    model: str,
) -> tuple:
    """Build a stable cache key for an individual relevance judgment."""
    content_hash = hashlib.sha256(
        chunk["content"].encode("utf-8")
    ).hexdigest()

    normalized_question = " ".join(question.split()).casefold()

    return (
        normalized_question,
        chunk["chunk_id"],
        content_hash,
        model,
        _CHUNK_CACHE_PROMPT_VERSION,
    )


def _model_identifier(llm) -> str:
    """Return the model identifier used for cache separation."""
    for attribute in ("model_name", "model"):
        value = getattr(llm, attribute, None)

        if isinstance(value, str) and value.strip():
            return value.strip()

    # Isolate injected clients that do not expose their model name.
    return f"{type(llm).__qualname__}:{id(llm)}"


def _prepare_chunk(document) -> dict:
    """Validate and prepare a document for chunk relevance evaluation."""
    metadata = getattr(document, "metadata", None)
    content = getattr(document, "page_content", None)

    if not isinstance(metadata, dict):
        raise ValueError(
            "A document must contain dictionary metadata."
        )

    document_id = metadata.get("document_id")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError(
            "A document is missing its document_id metadata."
        )

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"Document {document_id} has empty or invalid content."
        )

    return {
        "chunk_id": document_id,
        "content": content.strip(),
    }


def _validate_chunk_judgments(
    result: dict,
    expected_ids: set[str],
) -> dict[str, dict]:
    """Validate that a batch contains one judgment per supplied chunk."""
    if not isinstance(result, dict):
        raise ValueError("Chunk evaluation response must be an object.")

    judgments = result.get("judgments")

    if not isinstance(judgments, list):
        raise ValueError(
            "Chunk evaluation response must contain a judgments list."
        )

    validated = {}

    for judgment in judgments:
        if not isinstance(judgment, dict):
            raise ValueError("Invalid chunk judgment.")

        chunk_id = judgment.get("chunk_id")
        relevant = judgment.get("relevant")
        reason = judgment.get("reason", "")

        if not isinstance(chunk_id, str) or chunk_id not in expected_ids:
            raise ValueError(
                "Chunk evaluation returned an unknown chunk ID."
            )

        if chunk_id in validated:
            raise ValueError(
                f"Duplicate judgment returned for chunk {chunk_id}."
            )

        if not isinstance(relevant, bool):
            raise ValueError(
                f"Invalid relevance judgment for chunk {chunk_id}."
            )

        if not isinstance(reason, str):
            raise ValueError(
                f"Invalid relevance reason for chunk {chunk_id}."
            )

        validated[chunk_id] = {
            "relevant": relevant,
            "reason": reason.strip(),
        }

    if expected_ids - set(validated):
        raise ValueError(
            "Chunk evaluation omitted one or more supplied chunks."
        )

    return validated


def _build_chunk_batches(
    question: str,
    chunks: list[dict],
    max_batch_size: int,
) -> list[list[dict]]:
    """Build batches constrained by count and estimated token usage."""
    batches = []
    current_batch = []

    for chunk in chunks:
        proposed_batch = current_batch + [chunk]
        estimated_tokens = _estimate_chunk_batch_tokens(
            question,
            proposed_batch,
        )

        exceeds_limit = (
            len(proposed_batch) > max_batch_size
            or estimated_tokens > _CHUNK_EVALUATION_TPM_BUDGET
        )

        if current_batch and exceeds_limit:
            batches.append(current_batch)
            current_batch = [chunk]
            estimated_tokens = _estimate_chunk_batch_tokens(
                question,
                current_batch,
            )
        else:
            current_batch = proposed_batch

        if estimated_tokens > _CHUNK_EVALUATION_TPM_BUDGET:
            raise ValueError(
                "A single chunk is too large for the configured "
                "token budget. Reduce the chunk content size "
                "before evaluation."
            )

    if current_batch:
        batches.append(current_batch)

    return batches


def _get_cached_judgments(
    question: str,
    chunks: list[dict],
    model: str,
) -> tuple[dict, list, dict]:
    """Separate cached chunks from chunks requiring evaluation."""
    details_by_id = {}
    uncached_chunks = []
    cache_keys = {}

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        cache_key = _chunk_cache_key(question, chunk, model)
        cache_keys[chunk_id] = cache_key

        cached_judgment = _SHARED_CHUNK_JUDGMENT_CACHE.get(cache_key)

        if cached_judgment is None:
            uncached_chunks.append(chunk)
        else:
            details_by_id[chunk_id] = cached_judgment

    return details_by_id, uncached_chunks, cache_keys


def _evaluate_uncached_batches(  # pylint: disable=too-many-locals
    question: str,
    chunks: list[dict],
    llm,
    evaluate_batch,
    state: dict,
) -> None:
    """Evaluate uncached chunks and cache each validated batch."""
    batches = _build_chunk_batches(
        question,
        chunks,
        state["batch_size"],
    )

    worker_name = state["worker_name"]
    rate_limiter = state["rate_limiter"]

    for batch_index, batch in enumerate(batches):
        estimated_tokens = _estimate_chunk_batch_tokens(
            question,
            batch,
        )

        rate_limiter.acquire(estimated_tokens)

        logger.info(
            "%s evaluating batch %d/%d containing %d chunks "
            "(estimated %d tokens).",
            worker_name,
            batch_index + 1,
            len(batches),
            len(batch),
            estimated_tokens,
        )

        # The callback validates the model response before returning.
        judgments = evaluate_batch(
            question,
            batch,
            llm,
            batch_index,
        )

        for chunk in batch:
            chunk_id = chunk["chunk_id"]
            judgment = judgments[chunk_id]

            validated_judgment = {
                "relevant": judgment["relevant"],
                "reason": judgment["reason"],
            }

            state["details_by_id"][chunk_id] = validated_judgment

            # Cache successful batches immediately. If the other worker
            # fails, these judgments remain available for the next attempt.
            _SHARED_CHUNK_JUDGMENT_CACHE.set(
                state["cache_keys"][chunk_id],
                validated_judgment,
            )


def _evaluate_worker(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    question: str,
    chunks: list[dict],
    llm,
    batch_size: int,
    evaluate_batch,
    rate_limiter: _TokenRateLimiter,
    worker_name: str,
) -> dict:
    """Evaluate one worker's assigned chunks and return its judgments."""
    if not chunks:
        return {}

    model = _model_identifier(llm)

    details_by_id, uncached_chunks, cache_keys = (
        _get_cached_judgments(question, chunks, model)
    )

    state = {
        "batch_size": batch_size,
        "cache_keys": cache_keys,
        "details_by_id": details_by_id,
        "rate_limiter": rate_limiter,
        "worker_name": worker_name,
    }

    logger.info(
        "%s received %d chunks; %d require evaluation and %d "
        "were found in cache.",
        worker_name,
        len(chunks),
        len(uncached_chunks),
        len(details_by_id),
    )

    _evaluate_uncached_batches(
        question,
        uncached_chunks,
        llm,
        evaluate_batch,
        state,
    )

    return details_by_id


def _split_chunks_by_token_load(
    question: str,
    chunks: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Greedily balance chunks between workers by estimated token load.

    Each chunk remains intact. The largest estimated chunks are assigned
    first to whichever worker currently has the lower estimated load.
    """
    if len(chunks) <= 1:
        return chunks, []

    weighted_chunks = [
        (
            index,
            chunk,
            _estimate_chunk_batch_tokens(question, [chunk]),
        )
        for index, chunk in enumerate(chunks)
    ]

    # Largest-first greedy assignment reduces the difference in total
    # estimated workload between the two workers.
    weighted_chunks.sort(
        key=lambda item: (-item[2], item[0])
    )

    worker_chunks = [[], []]
    worker_loads = [0, 0]

    for original_index, chunk, estimated_tokens in weighted_chunks:
        worker_index = (
            0 if worker_loads[0] <= worker_loads[1] else 1
        )

        worker_chunks[worker_index].append(
            (original_index, chunk)
        )
        worker_loads[worker_index] += estimated_tokens

    # Restore original document order within each worker.
    first_worker = [
        chunk
        for _, chunk in sorted(worker_chunks[0], key=lambda item: item[0])
    ]
    second_worker = [
        chunk
        for _, chunk in sorted(worker_chunks[1], key=lambda item: item[0])
    ]

    logger.info(
        "Chunk workload split: API 5=%d chunks/%d estimated tokens; "
        "API 6=%d chunks/%d estimated tokens.",
        len(first_worker),
        worker_loads[0],
        len(second_worker),
        worker_loads[1],
    )

    return first_worker, second_worker


def _build_chunk_evaluation_result(
    question: str,
    chunks: list[dict],
    details_by_id: dict,
) -> dict:
    """Build the public chunk-relevance result in original chunk order."""
    expected_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    actual_ids = set(details_by_id)

    if actual_ids != expected_ids:
        missing_ids = expected_ids - actual_ids
        unexpected_ids = actual_ids - expected_ids

        raise ValueError(
            "Chunk evaluation result is incomplete or contains "
            f"unexpected IDs. Missing: {len(missing_ids)}; "
            f"unexpected: {len(unexpected_ids)}."
        )

    details = [
        {
            "document_id": chunk["chunk_id"],
            "relevant": details_by_id[chunk["chunk_id"]]["relevant"],
            "reason": details_by_id[chunk["chunk_id"]]["reason"],
        }
        for chunk in chunks
    ]

    relevant_ids = [
        item["document_id"]
        for item in details
        if item["relevant"]
    ]

    return {
        "question": question,
        "total_chunks": len(chunks),
        "relevant_count": len(relevant_ids),
        "relevant_ids": relevant_ids,
        "details": details,
    }


def evaluate_chunk_relevance(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    question: str,
    documents: list,
    llm,
    batch_size: int,
    evaluate_batch,
    llm_2=None,
) -> dict:
    """Evaluate unique chunks using one or two concurrent API workers.

    API 5 uses ``llm``. API 6 uses ``llm_2`` when supplied.

    With two workers, unique chunks are distributed by estimated token
    load, evaluated concurrently, and merged in original document order.

    The evaluate_batch callback is supplied by backend.evaluation.
    This keeps LLM invocation and response parsing compatible with
    existing tests and injected LLM clients.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if not isinstance(documents, list) or not documents:
        raise ValueError("Document collection must not be empty.")

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("Chunk batch size must be a positive integer.")

    unique_chunks = {}

    for document in documents:
        chunk = _prepare_chunk(document)
        unique_chunks.setdefault(chunk["chunk_id"], chunk)

    chunks = list(unique_chunks.values())

    # Preserve the original single-worker execution path for legacy
    # callers and tests that do not provide a second LLM.
    if llm_2 is None:
        return _evaluate_single_worker(
            question=question,
            chunks=chunks,
            llm=llm,
            batch_size=batch_size,
            evaluate_batch=evaluate_batch,
        )

    first_worker_chunks, second_worker_chunks = (
        _split_chunks_by_token_load(question, chunks)
    )

    # Both workers use independent LLM clients and token limiters.
    with ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="chunk-evaluation",
    ) as executor:
        first_future = executor.submit(
            _evaluate_worker,
            question,
            first_worker_chunks,
            llm,
            batch_size,
            evaluate_batch,
            _SHARED_CHUNK_RATE_LIMITER,
            "API 5",
        )

        second_future = executor.submit(
            _evaluate_worker,
            question,
            second_worker_chunks,
            llm_2,
            batch_size,
            evaluate_batch,
            _SHARED_CHUNK_RATE_LIMITER_2,
            "API 6",
        )

        # Calling result() propagates worker exceptions. The executor
        # waits for the other submitted worker before leaving its context.
        first_details = first_future.result()
        second_details = second_future.result()

    merged_details = dict(first_details)

    for chunk_id, judgment in second_details.items():
        if chunk_id in merged_details:
            raise ValueError(
                f"Duplicate chunk judgment detected for {chunk_id}."
            )

        merged_details[chunk_id] = judgment

    return _build_chunk_evaluation_result(
        question,
        chunks,
        merged_details,
    )


def _evaluate_single_worker(
    question: str,
    chunks: list[dict],
    llm,
    batch_size: int,
    evaluate_batch,
) -> dict:
    """Preserve the original single-worker API 5 execution path."""
    model = _model_identifier(llm)

    details_by_id, uncached_chunks, cache_keys = (
        _get_cached_judgments(question, chunks, model)
    )

    state = {
        "batch_size": batch_size,
        "cache_keys": cache_keys,
        "details_by_id": details_by_id,
        "rate_limiter": _SHARED_CHUNK_RATE_LIMITER,
        "worker_name": "API 5",
    }

    _evaluate_uncached_batches(
        question,
        uncached_chunks,
        llm,
        evaluate_batch,
        state,
    )

    return _build_chunk_evaluation_result(
        question,
        chunks,
        details_by_id,
    )
