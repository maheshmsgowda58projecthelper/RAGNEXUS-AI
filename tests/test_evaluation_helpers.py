
"""Tests for parallel chunk-relevance evaluation helpers."""

from threading import Barrier
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import backend.evaluation_helpers as helpers


class NoOpRateLimiter: # pylint: disable=too-few-public-methods
    """Avoid real waiting during helper tests."""

    def acquire(self, estimated_tokens):
        """Accept an estimated token request immediately."""


@pytest.fixture(autouse=True)
def isolate_chunk_evaluation(monkeypatch):
    """Reset shared cache and replace rate limiters for each test."""
    helpers.clear_shared_chunk_judgment_cache()

    monkeypatch.setattr(
        helpers,
        "_SHARED_CHUNK_RATE_LIMITER",
        NoOpRateLimiter(),
    )
    monkeypatch.setattr(
        helpers,
        "_SHARED_CHUNK_RATE_LIMITER_2",
        NoOpRateLimiter(),
    )

    yield

    helpers.clear_shared_chunk_judgment_cache()


def make_documents(count=4, content_length=100):
    """Create documents with unique IDs and configurable content sizes."""
    return [
        Document(
            page_content=f"Content {index} " + ("x" * content_length),
            metadata={"document_id": f"chunk-{index}"},
        )
        for index in range(count)
    ]


def make_llm(model_name):
    """Create an identifiable mock LLM client."""
    return SimpleNamespace(model_name=model_name)


def make_judgments(_question, batch, llm, _start):
    """Return one valid judgment for every chunk in a batch."""
    return {
        chunk["chunk_id"]: {
            "relevant": True,
            "reason": f"Evaluated by {llm.model_name}",
        }
        for chunk in batch
    }


def test_two_workers_execute_concurrently():
    """Verify that both API workers reach evaluation simultaneously."""
    documents = make_documents(count=4)
    llm_1 = make_llm("api-5-model")
    llm_2 = make_llm("api-6-model")

    barrier = Barrier(2)
    executed_workers = set()


    def concurrent_callback(question, batch, llm, start):
        executed_workers.add(llm.model_name)

        # Both workers must reach this point before either continues.
        barrier.wait(timeout=5)

        return make_judgments(question, batch, llm, start)

    result = helpers.evaluate_chunk_relevance(
        question="Explain the supplied documents.",
        documents=documents,
        llm=llm_1,
        llm_2=llm_2,
        batch_size=10,
        evaluate_batch=concurrent_callback,
    )

    assert executed_workers == {
        "api-5-model",
        "api-6-model",
    }
    assert result["total_chunks"] == 4
    assert result["relevant_count"] == 4


def test_token_balanced_split_preserves_chunks():
    """Distribute complete chunks using estimated token load."""
    # pylint: disable=protected-access
    documents = [
        Document(
            page_content="A" * 1000,
            metadata={"document_id": "large-a"},
        ),
        Document(
            page_content="B" * 900,
            metadata={"document_id": "large-b"},
        ),
        Document(
            page_content="C" * 100,
            metadata={"document_id": "small-a"},
        ),
        Document(
            page_content="D" * 100,
            metadata={"document_id": "small-b"},
        ),
    ]

    chunks = [
        helpers._prepare_chunk(document)
        for document in documents
    ]

    first, second = helpers._split_chunks_by_token_load(
        "Test question",
        chunks,
    )

    first_ids = [chunk["chunk_id"] for chunk in first]
    second_ids = [chunk["chunk_id"] for chunk in second]

    assert first
    assert second
    assert set(first_ids).isdisjoint(second_ids)
    assert set(first_ids + second_ids) == {
        chunk["chunk_id"] for chunk in chunks
    }

    first_load = sum(
        helpers._estimate_chunk_batch_tokens("Test question", [chunk])
        for chunk in first
    )
    second_load = sum(
        helpers._estimate_chunk_batch_tokens("Test question", [chunk])
        for chunk in second
    )

    largest_chunk_load = max(
        helpers._estimate_chunk_batch_tokens("Test question", [chunk])
        for chunk in chunks
    )

    assert abs(first_load - second_load) <= largest_chunk_load


def test_two_worker_results_preserve_original_document_order():
    """Merge judgments in original order regardless of worker assignment."""
    documents = make_documents(count=6)

    result = helpers.evaluate_chunk_relevance(
        question="Test question",
        documents=documents,
        llm=make_llm("api-5-model"),
        llm_2=make_llm("api-6-model"),
        batch_size=10,
        evaluate_batch=make_judgments,
    )

    expected_ids = [
        f"chunk-{index}"
        for index in range(6)
    ]

    actual_ids = [
        item["document_id"]
        for item in result["details"]
    ]

    assert actual_ids == expected_ids
    assert result["total_chunks"] == 6
    assert result["relevant_count"] == 6
    assert result["relevant_ids"] == expected_ids


def test_duplicate_document_ids_are_evaluated_once():
    """Keep the first occurrence of each document ID."""
    # pylint: disable=protected-access
    documents = [
        Document(
            page_content="Original content",
            metadata={"document_id": "duplicate-id"},
        ),
        Document(
            page_content="Different duplicate content",
            metadata={"document_id": "duplicate-id"},
        ),
    ]

    evaluated_chunks = []

    def recording_callback(question, batch, llm, start):
        evaluated_chunks.extend(batch)
        return make_judgments(question, batch, llm, start)

    result = helpers.evaluate_chunk_relevance(
        question="Test question",
        documents=documents,
        llm=make_llm("api-5-model"),
        llm_2=make_llm("api-6-model"),
        batch_size=10,
        evaluate_batch=recording_callback,
    )

    assert result["total_chunks"] == 1
    assert len(evaluated_chunks) == 1
    assert evaluated_chunks[0]["content"] == "Original content"


def test_cached_judgments_are_reused():
    """Do not call either worker again for cached judgments."""
    # pylint: disable=protected-access
    documents = make_documents(count=4)
    calls = []

    def counting_callback(question, batch, llm, start):
        calls.append(llm.model_name)
        return make_judgments(question, batch, llm, start)

    llm_1 = make_llm("cache-api-5")
    llm_2 = make_llm("cache-api-6")

    first_result = helpers.evaluate_chunk_relevance(
        question="Cache test question",
        documents=documents,
        llm=llm_1,
        llm_2=llm_2,
        batch_size=10,
        evaluate_batch=counting_callback,
    )

    first_call_count = len(calls)

    second_result = helpers.evaluate_chunk_relevance(
        question="Cache test question",
        documents=documents,
        llm=llm_1,
        llm_2=llm_2,
        batch_size=10,
        evaluate_batch=counting_callback,
    )

    assert first_call_count == 2
    assert len(calls) == first_call_count
    assert first_result == second_result
    assert helpers.get_shared_chunk_judgment_cache_info()["size"] == 4


def test_single_worker_backward_compatibility():
    """Preserve evaluation behavior when API 6 is not supplied."""
    # pylint: disable=protected-access
    documents = make_documents(count=3)
    calls = []

    def recording_callback(question, batch, llm, start):
        calls.append(llm.model_name)
        return make_judgments(question, batch, llm, start)

    result = helpers.evaluate_chunk_relevance(
        question="Legacy evaluation question",
        documents=documents,
        llm=make_llm("legacy-api-5"),
        batch_size=10,
        evaluate_batch=recording_callback,
    )

    assert calls == ["legacy-api-5"]
    assert result["total_chunks"] == 3
    assert result["relevant_count"] == 3


def test_worker_failure_propagates_without_partial_result():
    """Do not return a successful result when either worker fails."""
    # pylint: disable=protected-access
    documents = make_documents(count=4)

    def failing_callback(question, batch, llm, start):
        if llm.model_name == "failing-api-6":
            raise RuntimeError("API 6 unavailable")

        return make_judgments(question, batch, llm, start)

    with pytest.raises(RuntimeError, match="API 6 unavailable"):
        helpers.evaluate_chunk_relevance(
            question="Failure test question",
            documents=documents,
            llm=make_llm("working-api-5"),
            llm_2=make_llm("failing-api-6"),
            batch_size=10,
            evaluate_batch=failing_callback,
        )


def test_invalid_document_id_is_rejected():
    """Reject documents without document_id metadata."""
    # pylint: disable=protected-access
    documents = [
        Document(
            page_content="Some content",
            metadata={},
        )
    ]

    with pytest.raises(ValueError, match="document_id"):
        helpers.evaluate_chunk_relevance(
            question="Test question",
            documents=documents,
            llm=make_llm("api-5-model"),
            llm_2=make_llm("api-6-model"),
            batch_size=10,
            evaluate_batch=make_judgments,
        )


def test_invalid_batch_size_is_rejected():
    """Reject zero batch size before starting workers."""
    # pylint: disable=protected-access
    with pytest.raises(
        ValueError,
        match="positive integer",
    ):
        helpers.evaluate_chunk_relevance(
            question="Test question",
            documents=make_documents(),
            llm=make_llm("api-5-model"),
            llm_2=make_llm("api-6-model"),
            batch_size=0,
            evaluate_batch=make_judgments,
        )
