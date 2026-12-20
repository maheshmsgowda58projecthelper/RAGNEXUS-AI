
"""Tests for Self-RAG node operations."""

from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4

import pytest
from httpx import HTTPError
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.nodes import RAGNodes
from tests.fakes import (
    EMPTY_GRAPH,
    FakeCache,
    FakeGraphStore,
    FakeKeywordStore,
    FakeVectorStore,
)


SESSION_ID = str(uuid4())


def make_llm(response):
    """Create a fake language model returning a fixed response."""
    return RunnableLambda(lambda _prompt: AIMessage(content=response))


def test_retrieve_returns_documents_without_graph_lookup():
    """Verify retrieval uses FAISS without querying Neo4j."""
    document = Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={
            "filename": "python.txt",
            "page": 1,
            "document_id": "doc-1",
        },
    )
    vector = FakeVectorStore([document])
    graph = FakeGraphStore()
    nodes = RAGNodes(vector, graph, llm=make_llm(""))

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "What is Python?",
    })

    assert result["documents"] == [document]
    assert result["retrieved_documents"] == result["documents"]
    assert "Python is a programming language" in result["context"]
    assert result["sources"][0]["filename"] == "python.txt"
    assert result["citations"] == ["doc-1"]
    assert result["graph_data"] == EMPTY_GRAPH
    assert result["graph_context"] == ""
    assert vector.requested_session == SESSION_ID
    assert graph.retrieve_calls == 0


def test_retrieve_handles_empty_vector_results():
    """Verify empty FAISS results do not trigger graph retrieval."""
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(""),
    )

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "Question",
    })

    assert result["documents"] == []
    assert result["graph_data"] == EMPTY_GRAPH
    assert result["graph_context"] == ""
    assert graph.retrieve_calls == 0


def test_retrieve_combines_vector_and_keyword_results():
    """Verify hybrid retrieval fuses and deduplicates both result sets."""
    vector_documents = [
        Document(
            page_content="Vector-only content.",
            metadata={"document_id": "vector-1"},
        ),
        Document(
            page_content="Shared content.",
            metadata={"document_id": "shared-1"},
        ),
    ]
    keyword_documents = [
        Document(
            page_content="Shared content.",
            metadata={"document_id": "shared-1"},
        ),
        Document(
            page_content="Keyword-only content.",
            metadata={"document_id": "keyword-1"},
        ),
    ]

    vector = FakeVectorStore(vector_documents)
    keyword = FakeKeywordStore(keyword_documents)
    graph = FakeGraphStore()

    nodes = RAGNodes(
        vector,
        graph,
        llm=make_llm(""),
        keyword_store=keyword,
    )

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "Find relevant content",
    })

    document_ids = [
        document.metadata["document_id"]
        for document in result["documents"]
    ]

    assert len(document_ids) == 3
    assert set(document_ids) == {
        "vector-1",
        "shared-1",
        "keyword-1",
    }
    assert document_ids[0] == "shared-1"
    assert vector.requested_session == SESSION_ID
    assert keyword.requested_session == SESSION_ID
    assert keyword.retrieve_calls == 1
    assert keyword.requested_k[0] is not None
    assert graph.retrieve_calls == 0


def test_retrieve_handles_keyword_results_without_vector_results():
    """Verify keyword results remain available when FAISS returns none."""
    keyword_document = Document(
        page_content="Found through keyword search.",
        metadata={"document_id": "keyword-1"},
    )

    vector = FakeVectorStore()
    keyword = FakeKeywordStore([keyword_document])

    nodes = RAGNodes(
        vector,
        FakeGraphStore(),
        llm=make_llm(""),
        keyword_store=keyword,
    )

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "Search for a specific term",
    })

    assert result["documents"] == [keyword_document]
    assert keyword.requested_session == SESSION_ID
    assert keyword.retrieve_calls == 1


def test_cache_lookup_hit():
    """Verify a cache hit returns the cached answer and graph."""
    cached = {
        "answer": "Python is a language.",
        "sources": [],
        "citations": [],
        "context": "Python context",
        "graph_context": "Entity: Python",
        "graph_data": {
            "nodes": [{"id": "1", "name": "Python"}],
            "relationships": [],
        },
    }
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=FakeCache(cached),
        llm=make_llm(""),
    )

    result = nodes.cache_lookup({
        "session_id": SESSION_ID,
        "question": "What is Python?",
    })

    assert result["cache_hit"] is True
    assert result["answer"] == cached["answer"]
    assert result["graph_data"] == cached["graph_data"]
    assert result["graph_context"] == cached["graph_context"]


def test_cache_lookup_miss():
    """Verify a cache miss returns the expected state."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=FakeCache(),
        llm=make_llm(""),
    )

    result = nodes.cache_lookup({
        "session_id": SESSION_ID,
        "question": "Question",
    })

    assert result == {
        "cache_hit": False,
        "cache_status": "MISS",
    }


def test_cache_lookup_without_cache():
    """Verify cache lookup works when no cache is configured."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(""),
    )

    assert nodes.cache_lookup({
        "session_id": SESSION_ID,
        "question": "Question",
    }) == {
        "cache_hit": False,
        "cache_status": "DISABLED",
    }


def test_grade_documents_keeps_relevant_documents():
    """Verify relevant documents are retained after grading."""
    llm = make_llm('{"score": "yes", "reason": "Relevant"}')
    nodes = RAGNodes(FakeVectorStore(), FakeGraphStore(), llm=llm)

    document = Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={"filename": "python.txt", "document_id": "doc-1"},
    )

    result = nodes.grade_documents({
        "question": "What is Python?",
        "documents": [document],
    })

    assert result["relevant"] is True
    assert result["documents"] == [document]
    assert result["citations"] == ["doc-1"]
    assert "Python is a programming language" in result["context"]


def test_grade_documents_rejects_irrelevant_documents():
    """Verify irrelevant documents are rejected."""
    llm = make_llm('{"score": "no", "reason": "Not relevant"}')
    nodes = RAGNodes(FakeVectorStore(), FakeGraphStore(), llm=llm)

    document = Document(page_content="Unrelated content.")

    result = nodes.grade_documents({
        "question": "What is Python?",
        "documents": [document],
    })

    assert result["relevant"] is False
    assert not result["documents"]
    assert result["context"] == ""


def test_grade_documents_handles_api_failure():
    """Verify grading API failures are distinguished from irrelevant documents."""

    def failing_llm(_prompt):
        """Simulate a document-grading API failure."""
        raise HTTPError("Simulated Groq API connection failure")

    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=RunnableLambda(failing_llm),
    )

    document = Document(
        page_content="Python is a programming language.",
        metadata={
            "filename": "python.txt",
            "document_id": "doc-1",
        },
    )

    result = nodes.grade_documents({
        "question": "What is Python?",
        "documents": [document],
        "errors": [],
    })

    assert result["grading_failed"] is True
    assert result["relevant"] is False
    assert not result["documents"]
    assert result["context"] == ""
    assert not result["sources"]
    assert not result["citations"]
    assert "Document relevance grading failed." in result["errors"]


def test_generate_returns_answer():
    """Verify answer generation uses validated relevant evidence."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm("Python is a programming language."),
    )

    result = nodes.generate({
        "question": "What is Python?",
        "original_question": "What is Python?",
        "context": "Python is a programming language.",
        "chat_history": "",
        "relevant": True,
        "grading_failed": False,
    })

    assert result["answer"] == "Python is a programming language."


def test_grade_hallucination_yes():
    """Verify supported answers pass hallucination grading."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm('{"score": "yes", "reason": "Supported"}'),
    )

    result = nodes.grade_hallucination({
        "context": "Python is a language.",
        "answer": "Python is a language.",
    })

    assert result["grounded"] is True


def test_grade_hallucination_no():
    """Verify unsupported answers fail hallucination grading."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm('{"score": "no", "reason": "Unsupported"}'),
    )

    result = nodes.grade_hallucination({
        "context": "Python is a language.",
        "answer": "Python is a database.",
    })

    assert result["grounded"] is False


def test_grade_hallucination_fails_closed():
    """Verify invalid grader output is treated as ungrounded."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm("not valid JSON"),
    )

    result = nodes.grade_hallucination({
        "context": "Context",
        "answer": "Answer",
    })

    assert result["grounded"] is False


def test_grade_answer():
    """Verify answer relevance grading accepts a relevant answer."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm('{"score": "yes", "reason": "Answers question"}'),
    )

    result = nodes.grade_answer({
        "question": "What is Python?",
        "answer": "Python is a programming language.",
    })

    assert result["answer_relevant"] is True


def test_rewrite_question_increments_retry_count():
    """Verify rewriting updates the retrieval query, not the original question."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm("Explain the Python programming language"),
    )

    result = nodes.rewrite_question({
        "question": "Tell me about Python",
        "original_question": "Tell me about Python",
        "retrieval_query": "Tell me about Python",
        "chat_history": "",
        "retry_count": 0,
        "retrieval_retry_count": 0,
        "grounding_retry_count": 0,
        "rewrite_reason": "retrieval",
    })

    assert result["retrieval_query"] == (
        "Explain the Python programming language"
    )
    assert result["retrieval_retry_count"] == 1
    assert result["retry_count"] == 1
    assert "question" not in result


def test_rewrite_question_keeps_retry_counters_independent():
    """Verify grounding retries do not increment retrieval retries."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm("Clarify the Python answer"),
    )

    result = nodes.rewrite_question({
        "question": "Tell me about Python",
        "original_question": "Tell me about Python",
        "retrieval_query": "Tell me about Python",
        "chat_history": "",
        "retry_count": 1,
        "retrieval_retry_count": 1,
        "grounding_retry_count": 0,
        "rewrite_reason": "grounding",
    })

    assert "retrieval_retry_count" not in result
    assert result["grounding_retry_count"] == 1
    assert result["retry_count"] == 2


def test_store_cache_only_when_grounded_and_relevant():
    """Verify grounded and relevant answers are stored in the cache."""
    cache = FakeCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    state = {
        "session_id": SESSION_ID,
        "question": "Rewritten question",
        "original_question": "Original question",
        "answer": "Python is a language.",
        "sources": [],
        "citations": [],
        "context": "Python context",
        "graph_context": "",
        "graph_data": EMPTY_GRAPH,
        "grounded": True,
        "relevant": True,
        "answer_relevant": True,
        "graph_extraction_error": False,
    }

    result = nodes.store_cache(state)

    assert result == {"cache_stored": True}
    assert len(cache.stored) == 1
    assert cache.stored[0][1] == "Original question"


def test_store_cache_reports_failed_storage():
    """Verify unsuccessful cache writes are reported accurately."""
    cache = FakeCache(store_result=False)
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    state = {
        "session_id": SESSION_ID,
        "question": "Question",
        "original_question": "Original question",
        "answer": "Python is a language.",
        "sources": [],
        "citations": [],
        "context": "Python context",
        "graph_context": "",
        "graph_data": EMPTY_GRAPH,
        "grounded": True,
        "relevant": True,
        "answer_relevant": True,
        "grading_failed": False,
    }

    result = nodes.store_cache(state)

    assert result == {"cache_stored": False}
    assert len(cache.stored) == 1


def test_store_cache_skips_ungrounded_answer():
    """Verify ungrounded answers are not stored in the cache."""
    cache = FakeCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    result = nodes.store_cache({
        "session_id": SESSION_ID,
        "question": "Question",
        "grounded": False,
        "answer_relevant": True,
    })

    assert result == {"cache_stored": False}
    assert not cache.stored


def test_store_cache_skips_irrelevant_answer():
    """Verify answers without relevant evidence are not cached."""
    cache = FakeCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    result = nodes.store_cache({
        "session_id": SESSION_ID,
        "question": "Question",
        "original_question": "Question",
        "answer": "Answer",
        "context": "Some context",
        "grounded": True,
        "relevant": False,
        "answer_relevant": True,
        "graph_extraction_error": False,
    })

    assert result == {"cache_stored": False}
    assert not cache.stored


def test_store_cache_skips_empty_context():
    """Verify answers without supporting context are not cached."""
    cache = FakeCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    result = nodes.store_cache({
        "session_id": SESSION_ID,
        "question": "Question",
        "original_question": "Question",
        "answer": "Answer",
        "context": "",
        "grounded": True,
        "relevant": True,
        "answer_relevant": True,
        "graph_extraction_error": False,
    })

    assert result == {"cache_stored": False}
    assert not cache.stored


def test_store_cache_allows_graph_extraction_failure():
    """Verify graph extraction failure does not block valid answer caching."""
    cache = FakeCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    result = nodes.store_cache({
        "session_id": SESSION_ID,
        "question": "Question",
        "original_question": "Original question",
        "answer": "Python is a programming language.",
        "sources": [],
        "citations": [],
        "context": "Python is a programming language.",
        "graph_context": "",
        "graph_data": EMPTY_GRAPH,
        "grounded": True,
        "relevant": True,
        "answer_relevant": True,
        "grading_failed": False,
        "graph_extraction_error": True,
    })

    assert result == {"cache_stored": True}
    assert len(cache.stored) == 1
    assert cache.stored[0][1] == "Original question"


def test_retrieve_runs_vector_and_keyword_search_concurrently():
    """Verify both retrieval backends execute concurrently."""
    barrier = Barrier(2)
    vector_calls = []
    keyword_calls = []

    def similarity_search(session_id, question, k=None):
        """Simulate vector retrieval and synchronize concurrent execution."""
        del k
        vector_calls.append((session_id, question))
        barrier.wait(timeout=3)
        return [
            Document(
                page_content="Vector result.",
                metadata={"document_id": "vector-1"},
            )
        ]

    def keyword_search(session_id, question, k=None):
        """Simulate keyword retrieval and synchronize concurrent execution."""
        keyword_calls.append((session_id, question, k))
        barrier.wait(timeout=3)
        return [
            Document(
                page_content="Keyword result.",
                metadata={"document_id": "keyword-1"},
            )
        ]

    vector_store = SimpleNamespace(
        similarity_search=similarity_search,
    )
    keyword_store = SimpleNamespace(
        keyword_search=keyword_search,
    )

    nodes = RAGNodes(
        vector_store,
        FakeGraphStore(),
        llm=make_llm(""),
        keyword_store=keyword_store,
    )

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "Test concurrent retrieval",
    })

    assert len(result["documents"]) == 2
    assert vector_calls == [(SESSION_ID, "Test concurrent retrieval")]
    assert len(keyword_calls) == 1
    assert keyword_calls[0][:2] == (
        SESSION_ID,
        "Test concurrent retrieval",
    )
    assert keyword_calls[0][2] is not None


def test_retrieve_propagates_vector_search_failure():
    """Verify vector backend failures are not silently ignored."""

    def similarity_search(session_id, question, k=None):
        """Simulate a FAISS retrieval failure."""
        del session_id, question, k
        raise RuntimeError("FAISS unavailable")

    vector_store = SimpleNamespace(
        similarity_search=similarity_search,
    )

    nodes = RAGNodes(
        vector_store,
        FakeGraphStore(),
        llm=make_llm(""),
        keyword_store=FakeKeywordStore(),
    )

    with pytest.raises(RuntimeError, match="FAISS unavailable"):
        nodes.retrieve({
            "session_id": SESSION_ID,
            "question": "Test vector failure",
        })


def test_retrieve_propagates_keyword_search_failure():
    """Verify keyword backend failures are not silently ignored."""

    def keyword_search(session_id, question, k=None):
        """Simulate an SQLite FTS5 retrieval failure."""
        del session_id, question, k
        raise RuntimeError("SQLite FTS5 unavailable")

    keyword_store = SimpleNamespace(
        keyword_search=keyword_search,
    )

    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(""),
        keyword_store=keyword_store,
    )

    with pytest.raises(RuntimeError, match="SQLite FTS5 unavailable"):
        nodes.retrieve({
            "session_id": SESSION_ID,
            "question": "Test keyword failure",
        })


def test_generate_blocks_answer_without_relevant_evidence():
    """Verify generation does not run without validated evidence."""
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm("This answer must not be generated."),
    )

    result = nodes.generate({
        "question": "What is Python?",
        "original_question": "What is Python?",
        "context": "",
        "chat_history": "",
        "relevant": False,
        "grading_failed": False,
    })

    assert result["grounded"] is False
    assert result["answer_relevant"] is False
    assert result["answer"] != "This answer must not be generated."


def test_retrieve_passes_pinned_generation_to_vector_search():
    """Verify vector retrieval uses the request's pinned generation."""
    requested_generations = []

    def similarity_search(
        session_id,
        question,
        k=None,
        generation_id=None,
    ):
        """Capture the generation used for vector retrieval."""
        del session_id, question, k
        requested_generations.append(generation_id)
        return [
            Document(
                page_content="Generation-specific vector result.",
                metadata={"document_id": "vector-1"},
            )
        ]

    vector_store = SimpleNamespace(
        similarity_search=similarity_search,
    )
    nodes = RAGNodes(
        vector_store,
        FakeGraphStore(),
        llm=make_llm(""),
    )

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "Test pinned generation",
        "corpus_generation": "generation-123",
    })

    assert len(result["documents"]) == 1
    assert requested_generations == ["generation-123"]


def test_retrieve_passes_same_generation_to_hybrid_search():
    """Verify vector and keyword retrieval use the same generation."""
    vector_generations = []
    keyword_generations = []

    def similarity_search(
        session_id,
        question,
        k=None,
        generation_id=None,
    ):
        """Capture the vector generation."""
        del session_id, question, k
        vector_generations.append(generation_id)
        return [
            Document(
                page_content="Vector result.",
                metadata={"document_id": "vector-1"},
            )
        ]

    def keyword_search(
        session_id,
        question,
        k=None,
        generation_id=None,
    ):
        """Capture the keyword generation."""
        del session_id, question, k
        keyword_generations.append(generation_id)
        return [
            Document(
                page_content="Keyword result.",
                metadata={"document_id": "keyword-1"},
            )
        ]

    vector_store = SimpleNamespace(
        similarity_search=similarity_search,
    )
    keyword_store = SimpleNamespace(
        keyword_search=keyword_search,
    )

    nodes = RAGNodes(
        vector_store,
        FakeGraphStore(),
        llm=make_llm(""),
        keyword_store=keyword_store,
    )

    result = nodes.retrieve({
        "session_id": SESSION_ID,
        "question": "Test hybrid generation",
        "corpus_generation": "generation-456",
    })

    assert len(result["documents"]) == 2
    assert vector_generations == ["generation-456"]
    assert keyword_generations == ["generation-456"]


def test_cache_lookup_uses_pinned_corpus_version():
    """Verify cache lookup uses the request's captured corpus version."""

    # pylint: disable=too-few-public-methods
    class VersionAwareCache:
        """Cache fake that records the requested corpus version."""

        def __init__(self):
            self.requested_versions = []

        def lookup(
            self,
            session_id,
            question,
            corpus_version="default",
        ):
            """Capture the version used for cache lookup."""
            del session_id, question
            self.requested_versions.append(corpus_version)

    cache = VersionAwareCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    result = nodes.cache_lookup({
        "session_id": SESSION_ID,
        "question": "Test cache version",
        "corpus_version": "corpus-version-789",
    })

    assert result["cache_hit"] is False
    assert cache.requested_versions == ["corpus-version-789"]


def test_store_cache_uses_pinned_corpus_version():
    """Verify cache storage uses the request's captured corpus version."""

    # pylint: disable=too-few-public-methods
    class VersionAwareCache:
        """Cache fake that records stored corpus versions."""

        def __init__(self):
            self.stored_versions = []

        def store(
            self,
            session_id,
            question,
            response,
            corpus_version="default",
        ):
            """Capture the version used for cache storage."""
            del session_id, question, response
            self.stored_versions.append(corpus_version)
            return "cache-entry-123"

    cache = VersionAwareCache()
    nodes = RAGNodes(
        FakeVectorStore(),
        FakeGraphStore(),
        semantic_cache=cache,
        llm=make_llm(""),
    )

    result = nodes.store_cache({
        "session_id": SESSION_ID,
        "question": "Rewritten question",
        "original_question": "Original question",
        "answer": "Python is a language.",
        "sources": [],
        "citations": [],
        "context": "Python context",
        "graph_context": "",
        "graph_data": EMPTY_GRAPH,
        "grounded": True,
        "relevant": True,
        "answer_relevant": True,
        "graph_extraction_error": False,
        "corpus_version": "corpus-version-789",
    })

    assert result == {"cache_stored": True}
    assert cache.stored_versions == ["corpus-version-789"]
