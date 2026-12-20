
"""Tests for the LangGraph RAG workflow."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from httpx import HTTPError
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.graph import (
    GRADING_ERROR_ANSWER,
    NO_EVIDENCE_ANSWER,
    UNGROUNDED_ANSWER,
    build_rag_graph,
    run_rag,
)
from tests.fakes import (
    FakeCache,
    FakeGraphStore,
    FakeVectorStore,
    GRAPH_RESPONSE,
)


SESSION_ID = str(uuid4())


def make_llm(
    grounded=True,
    document_relevant=True,
    answer_relevant=True,
):
    """Create a deterministic fake language model."""

    def respond(prompt):
        """Return a response appropriate for the supplied prompt."""
        prompt_text = prompt.to_string()
        lowered = prompt_text.lower()

        # Knowledge graph extraction.
        if '"entities"' in prompt_text and '"relationships"' in prompt_text:
            response = GRAPH_RESPONSE

        # Document relevance grading.
        elif "retrieved document content:" in lowered:
            score = "yes" if document_relevant else "no"
            response = (
                f'{{"score": "{score}", "reason": "Document relevance"}}'
            )

        # Answer grounding evaluation.
        elif (
            "generated answer:" in lowered
            and "retrieved document context:" in lowered
        ):
            score = "yes" if grounded else "no"
            response = (
                f'{{"score": "{score}", "reason": "Grounding check"}}'
            )

        # Answer relevance evaluation.
        elif (
            "generated answer:" in lowered
            and "does the answer address the user's actual question" in lowered
        ):
            score = "yes" if answer_relevant else "no"
            response = (
                f'{{"score": "{score}", "reason": "Answer relevance"}}'
            )

        # Retrieval query rewriting.
        elif "rewrite this question for accurate document retrieval" in lowered:
            response = "Explain Python programming language."

        # RAG answer generation.
        elif (
            "answer this exact question using only the retrieved "
            "document context" in lowered
        ):
            response = "Python is a programming language."

        else:
            raise AssertionError(
                f"Fake LLM received an unrecognized prompt:\n{prompt_text}"
            )

        return AIMessage(content=response)

    return RunnableLambda(respond)


def make_document():
    """Create a document containing Python evidence."""
    return Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={
            "filename": "python.txt",
            "document_id": "doc-1",
            "file_document_id": "file-1",
        },
    )


def test_build_rag_graph():
    """Build the RAG graph with the supplied dependencies."""
    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    assert graph is not None


def test_run_rag_success():
    """Verify answer validation precedes question-time graph creation."""
    vector = FakeVectorStore([make_document()])
    graph_store = FakeGraphStore()
    cache = FakeCache()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=cache,
        llm=make_llm(),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert result["answer"] == "Python is a programming language."
    assert result["question"] == "What is Python?"
    assert result["cache_hit"] is False
    assert result["cache_status"] == "MISS"
    assert result["grounded"] is True
    assert result["answer_relevant"] is True
    assert "doc-1" in result["citations"]

    assert result["retrieved_count"] == 1
    assert result["retrieval_seconds"] >= 0
    assert result["generation_seconds"] >= 0
    assert result["total_seconds"] >= 0

    assert vector.retrieve_calls > 0
    assert graph_store.entities
    assert graph_store.relationships
    assert graph_store.documents
    assert graph_store.links
    assert graph_store.retrieve_calls == 1

    assert all(
        session_id == SESSION_ID
        for session_id in graph_store.requested_sessions
    )

    assert len(cache.stored) == 1


def test_run_rag_rejects_empty_question():
    """Reject a question containing only whitespace."""
    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    with pytest.raises(ValueError, match="Question must not be empty"):
        run_rag(graph, SESSION_ID, "   ")


def test_run_rag_rejects_non_string_question():
    """Reject a question that is not a string."""
    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    with pytest.raises(ValueError, match="Question must not be empty"):
        run_rag(graph, SESSION_ID, None)


def test_run_rag_rejects_empty_corpus_version():
    """Reject an empty corpus version."""
    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    with pytest.raises(
        ValueError,
        match="corpus_version must be a non-empty string",
    ):
        run_rag(
            graph,
            SESSION_ID,
            "What is Python?",
            corpus_version="   ",
        )


def test_run_rag_rejects_non_string_corpus_version():
    """Reject a corpus version that is not a string."""
    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    with pytest.raises(
        ValueError,
        match="corpus_version must be a non-empty string",
    ):
        run_rag(
            graph,
            SESSION_ID,
            "What is Python?",
            corpus_version=None,
        )


def test_run_rag_rejects_non_string_chat_history():
    """Reject chat history that is not a string."""
    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    with pytest.raises(
        TypeError,
        match="chat_history must be a string",
    ):
        run_rag(
            graph,
            SESSION_ID,
            "What is Python?",
            chat_history=[],
        )


def test_run_rag_cache_hit_skips_retrieval_and_graph():
    """Return a cached response without retrieval or graph operations."""
    cached_response = {
        "answer": "Cached Python answer.",
        "sources": [{"source_id": "cached-doc"}],
        "citations": ["cached-doc"],
        "context": "Cached context",
        "graph_context": "Cached graph context",
        "graph_data": {
            "nodes": [{"id": "cached", "name": "Python"}],
            "relationships": [],
        },
    }

    vector = FakeVectorStore()
    graph_store = FakeGraphStore()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=FakeCache(cached_response),
        llm=make_llm(),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert result["answer"] == "Cached Python answer."
    assert result["cache_hit"] is True
    assert result["cache_status"] == "HIT"
    assert result["citations"] == ["cached-doc"]
    assert result["graph_data"] == cached_response["graph_data"]
    assert result["graph_context"] == cached_response["graph_context"]

    assert vector.retrieve_calls == 0
    assert graph_store.retrieve_calls == 0
    assert not graph_store.documents
    assert not graph_store.entities
    assert not graph_store.relationships


def test_run_rag_rejects_when_retrieval_retry_finds_no_relevant_documents():
    """Reject the question when both retrieval attempts lack relevant evidence."""
    vector = FakeVectorStore([make_document()])
    graph_store = FakeGraphStore()
    cache = FakeCache()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=cache,
        llm=make_llm(
            document_relevant=False,
            answer_relevant=False,
        ),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert vector.retrieve_calls == 2
    assert vector.search_queries == [
        "What is Python?",
        "Explain Python programming language.",
    ]

    assert result["question"] == "What is Python?"
    assert result["answer"] == NO_EVIDENCE_ANSWER
    assert result["grounded"] is False
    assert result["answer_relevant"] is False
    assert result["relevant"] is False
    assert result["retrieval_retry_count"] == 1
    assert result["grounding_retry_count"] == 0

    assert not graph_store.documents
    assert not graph_store.entities
    assert not graph_store.relationships
    assert graph_store.retrieve_calls == 0
    assert not cache.stored


def test_run_rag_rejects_when_document_grading_api_fails():
    """Reject the request when document relevance grading fails."""

    def fail_grading(_prompt):
        """Simulate a Groq API connection failure."""
        raise HTTPError("Simulated Groq API connection failure")

    vector = FakeVectorStore([make_document()])
    graph_store = FakeGraphStore()
    cache = FakeCache()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=cache,
        llm=RunnableLambda(fail_grading),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert vector.retrieve_calls == 1
    assert result["question"] == "What is Python?"
    assert result["answer"] == GRADING_ERROR_ANSWER
    assert result["grading_failed"] is True
    assert result["relevant"] is False
    assert result["grounded"] is False
    assert result["answer_relevant"] is False

    assert "Document relevance grading failed." in result["errors"]

    assert not graph_store.documents
    assert not graph_store.entities
    assert not graph_store.relationships
    assert graph_store.retrieve_calls == 0
    assert not cache.stored


def test_run_rag_rejects_answer_after_grounding_retry_fails():
    """Reject an answer when both generation attempts fail grounding."""
    vector = FakeVectorStore([make_document()])
    graph_store = FakeGraphStore()
    cache = FakeCache()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=cache,
        llm=make_llm(grounded=False),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert vector.retrieve_calls == 2
    assert result["question"] == "What is Python?"
    assert result["answer"] == UNGROUNDED_ANSWER
    assert result["grounded"] is False
    assert result["answer_relevant"] is False
    assert result["relevant"] is True
    assert result["retrieval_retry_count"] == 0
    assert result["grounding_retry_count"] == 1

    assert not graph_store.documents
    assert not graph_store.entities
    assert not graph_store.relationships
    assert graph_store.retrieve_calls == 0
    assert not cache.stored


def test_run_rag_skips_graph_when_answer_is_not_relevant():
    """Do not extract a graph when the answer is irrelevant."""
    vector = FakeVectorStore([make_document()])
    graph_store = FakeGraphStore()
    cache = FakeCache()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=cache,
        llm=make_llm(answer_relevant=False),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert result["grounded"] is True
    assert result["answer_relevant"] is False

    assert not graph_store.documents
    assert not graph_store.entities
    assert not graph_store.relationships
    assert graph_store.retrieve_calls == 0
    assert not cache.stored


def test_run_rag_skips_graph_when_answer_is_not_grounded():
    """Verify an ungrounded answer does not trigger graph extraction."""
    vector = FakeVectorStore()
    graph_store = FakeGraphStore()
    cache = FakeCache()

    graph = build_rag_graph(
        vector,
        graph_store,
        semantic_cache=cache,
        llm=make_llm(grounded=False),
    )

    result = run_rag(graph, SESSION_ID, "What is Python?")

    assert result["grounded"] is False
    assert not graph_store.documents
    assert not graph_store.entities
    assert not graph_store.relationships
    assert graph_store.retrieve_calls == 0
    assert not cache.stored


def test_run_rag_captures_snapshot_once_and_preserves_it(monkeypatch):
    """Pin one corpus snapshot for the entire graph invocation."""
    captured_state = {}
    snapshot_calls = []

    def snapshot(session_id):
        """Return the active generation and version."""
        snapshot_calls.append(session_id)

        return SimpleNamespace(
            generation_id="generation-original",
            corpus_version="version-original",
        )

    coordinator = SimpleNamespace(snapshot=snapshot)

    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
        corpus_coordinator=coordinator,
    )

    def fake_invoke(initial_state):
        """Capture initial state and simulate a later activation."""
        captured_state.update(initial_state)

        return {
            **initial_state,
            "answer": "Test answer",
            "corpus_generation": "generation-new",
            "corpus_version": "version-new",
        }

    monkeypatch.setattr(graph, "invoke", fake_invoke)

    result = run_rag(
        graph,
        SESSION_ID,
        "What is Python?",
    )

    assert snapshot_calls == [SESSION_ID]

    assert captured_state["corpus_generation"] == "generation-original"
    assert captured_state["corpus_version"] == "version-original"

    # The result must use the original snapshot, not changed graph values.
    assert result["corpus_generation"] == "generation-original"
    assert result["corpus_version"] == "version-original"
    assert result["answer"] == "Test answer"


def test_run_rag_explicit_coordinator_takes_precedence(monkeypatch):
    """Prefer the explicitly supplied coordinator over the graph coordinator."""
    attached_calls = []
    explicit_calls = []
    captured_state = {}

    def attached_snapshot(session_id):
        """Return the graph-attached coordinator snapshot."""
        attached_calls.append(session_id)

        return SimpleNamespace(
            generation_id="attached-generation",
            corpus_version="attached-version",
        )

    def explicit_snapshot(session_id):
        """Return the explicitly supplied coordinator snapshot."""
        explicit_calls.append(session_id)

        return SimpleNamespace(
            generation_id="explicit-generation",
            corpus_version="explicit-version",
        )

    attached_coordinator = SimpleNamespace(
        snapshot=attached_snapshot,
    )
    explicit_coordinator = SimpleNamespace(
        snapshot=explicit_snapshot,
    )

    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
        corpus_coordinator=attached_coordinator,
    )

    def fake_invoke(initial_state):
        """Capture the state passed to the compiled graph."""
        captured_state.update(initial_state)
        return initial_state

    monkeypatch.setattr(graph, "invoke", fake_invoke)

    result = run_rag(
        graph,
        SESSION_ID,
        "What is Python?",
        corpus_coordinator=explicit_coordinator,
    )

    assert explicit_calls == [SESSION_ID]
    assert not attached_calls

    assert captured_state["corpus_generation"] == "explicit-generation"
    assert captured_state["corpus_version"] == "explicit-version"

    assert result["corpus_generation"] == "explicit-generation"
    assert result["corpus_version"] == "explicit-version"


def test_run_rag_uses_legacy_snapshot_without_coordinator(monkeypatch):
    """Preserve legacy generation behavior when no coordinator is configured."""
    captured_state = {}

    graph = build_rag_graph(
        FakeVectorStore(),
        FakeGraphStore(),
        llm=make_llm(),
    )

    def fake_invoke(initial_state):
        """Capture the initial state passed to the graph."""
        captured_state.update(initial_state)
        return initial_state

    monkeypatch.setattr(graph, "invoke", fake_invoke)

    result = run_rag(
        graph,
        SESSION_ID,
        "What is Python?",
        corpus_version="legacy-version",
    )

    assert captured_state["corpus_generation"] == "legacy"
    assert captured_state["corpus_version"] == "legacy-version"

    assert result["corpus_generation"] == "legacy"
    assert result["corpus_version"] == "legacy-version"
