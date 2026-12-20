
"""Tests for Self-RAG evaluation dashboard helpers."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import frontend.evaluation_dashboard_helpers as helpers


def make_documents(count=3):
    """Create indexed documents with unique IDs."""
    # pylint: disable=protected-access,redefined-outer-name
    return [
        Document(
            page_content=f"Document content {index}",
            metadata={"document_id": f"chunk-{index}"},
        )
        for index in range(count)
    ]


class MockVectorStore:  # pylint: disable=too-few-public-methods
    """Mock vector store supporting complete-corpus retrieval."""
    # pylint: disable=protected-access,redefined-outer-name

    def __init__(self, documents):
        self.documents = documents
        self.calls = []

    def get_all_documents(self, session_id, generation_id):
        """Return documents for the requested generation."""
        # pylint: disable=protected-access,redefined-outer-name
        self.calls.append((session_id, generation_id))
        return self.documents


class MockEvaluator:  # pylint: disable=too-few-public-methods
    """Mock evaluator tracking chunk-evaluation calls."""
    # pylint: disable=protected-access,redefined-outer-name

    def __init__(self, relevant_ids=None):
        self.relevant_ids = (
            relevant_ids if relevant_ids is not None else ["chunk-0"]
        )
        self.calls = []

    def evaluate_chunk_relevance(self, question, documents):
        """Return complete-corpus relevance judgments."""
        # pylint: disable=protected-access,redefined-outer-name
        self.calls.append((question, documents))

        return {
            "relevant_ids": self.relevant_ids,
            "total_chunks": len(documents),
            "relevant_count": len(self.relevant_ids),
        }


@pytest.fixture
def dashboard_state(monkeypatch):
    """Provide isolated Streamlit session state."""
    # pylint: disable=protected-access,redefined-outer-name
    state = {}

    monkeypatch.setattr(
        helpers,
        "st",
        SimpleNamespace(session_state=state),
    )

    return state


@pytest.fixture
def corpus():
    """Provide a mock indexed corpus."""
    # pylint: disable=protected-access,redefined-outer-name
    documents = make_documents()

    return documents, MockVectorStore(documents)


def test_load_evaluation_corpus(corpus):
    """Load every chunk from the pinned corpus generation."""
    # pylint: disable=protected-access,redefined-outer-name
    documents, vector_store = corpus

    result, document_ids, signature = (
        helpers._load_evaluation_corpus(
            vector_store,
            "session-1",
            "generation-1",
        )
    )

    assert result == documents
    assert document_ids == ["chunk-0", "chunk-1", "chunk-2"]
    assert signature == ("chunk-0", "chunk-1", "chunk-2")
    assert vector_store.calls == [("session-1", "generation-1")]


def test_load_evaluation_corpus_rejects_empty_corpus():
    """Reject an empty indexed corpus."""
    # pylint: disable=protected-access,redefined-outer-name
    vector_store = MockVectorStore([])

    with pytest.raises(ValueError, match="No indexed document chunks"):
        helpers._load_evaluation_corpus(
            vector_store,
            "session-1",
            "generation-1",
        )


def test_load_evaluation_corpus_rejects_missing_document_id():
    """Reject chunks without valid document IDs."""
    # pylint: disable=protected-access,redefined-outer-name
    documents = [
        Document(
            page_content="Missing ID",
            metadata={},
        )
    ]

    with pytest.raises(ValueError, match="missing valid document IDs"):
        helpers._load_evaluation_corpus(
            MockVectorStore(documents),
            "session-1",
            "generation-1",
        )


def test_load_evaluation_corpus_rejects_duplicate_ids():
    """Reject duplicate IDs in the complete indexed corpus."""
    # pylint: disable=protected-access,redefined-outer-name
    documents = [
        Document(
            page_content="First",
            metadata={"document_id": "duplicate"},
        ),
        Document(
            page_content="Second",
            metadata={"document_id": "duplicate"},
        ),
    ]

    with pytest.raises(ValueError, match="duplicate document IDs"):
        helpers._load_evaluation_corpus(
            MockVectorStore(documents),
            "session-1",
            "generation-1",
        )


def test_validate_retrieval_judgments():
    """Accept valid judgments covering the complete corpus."""
    # pylint: disable=protected-access,redefined-outer-name
    document_ids = ["chunk-0", "chunk-1", "chunk-2"]

    judgments = {
        "relevant_ids": ["chunk-0", "chunk-2"],
        "total_chunks": 3,
        "relevant_count": 2,
    }

    assert helpers._validate_retrieval_judgments(
        judgments,
        document_ids,
    ) == (["chunk-0", "chunk-2"], 3, 2)


@pytest.mark.parametrize(
    ("judgments", "error"),
    [
        (None, "dictionary"),
        (
            {
                "relevant_ids": ["chunk-0"],
                "total_chunks": 2,
                "relevant_count": 1,
            },
            "total_chunks",
        ),
        (
            {
                "relevant_ids": ["chunk-0"],
                "total_chunks": 3,
                "relevant_count": 2,
            },
            "relevant_count",
        ),
        (
            {
                "relevant_ids": ["unknown"],
                "total_chunks": 3,
                "relevant_count": 1,
            },
            "outside the indexed corpus",
        ),
        (
            {
                "relevant_ids": ["chunk-0", "chunk-0"],
                "total_chunks": 3,
                "relevant_count": 2,
            },
            "duplicate",
        ),
    ],
)
def test_validate_retrieval_judgments_rejects_invalid_results(
    judgments,
    error,
):
    """Reject incomplete or invalid evaluator results."""
    # pylint: disable=protected-access,redefined-outer-name
    with pytest.raises(ValueError, match=error):
        helpers._validate_retrieval_judgments(
            judgments,
            ["chunk-0", "chunk-1", "chunk-2"],
        )


def test_valid_cached_retrieval_judgments():
    """Accept valid cached complete-corpus judgments."""
    # pylint: disable=protected-access,redefined-outer-name
    cached = {
        "relevant_ids": ["chunk-0"],
        "total_chunks": 3,
        "relevant_count": 1,
    }

    assert helpers._is_valid_cached_retrieval_judgments(
        cached,
        ["chunk-0", "chunk-1", "chunk-2"],
    )


def test_invalid_cached_retrieval_judgments():
    """Reject cached judgments containing unknown document IDs."""
    # pylint: disable=protected-access,redefined-outer-name
    cached = {
        "relevant_ids": ["unknown"],
        "total_chunks": 3,
        "relevant_count": 1,
    }

    assert not helpers._is_valid_cached_retrieval_judgments(
        cached,
        ["chunk-0", "chunk-1", "chunk-2"],
    )


def test_get_retrieval_judgments_evaluates_complete_corpus(
    dashboard_state,
    corpus,
):
    """Evaluate all indexed chunks and persist validated judgments."""
    # pylint: disable=protected-access,redefined-outer-name
    documents, vector_store = corpus
    evaluator = MockEvaluator()

    stores = {
        "session_id": "session-1",
        "vector_store": vector_store,
    }

    comparison = {
        "question": "What is covered?",
        "generation_id": "generation-1",
    }

    result = helpers._get_retrieval_judgments(
        evaluator,
        stores,
        comparison,
        "generation-1",
        "version-1",
    )

    assert result["relevant_ids"] == ["chunk-0"]
    assert result["total_chunks"] == 3
    assert result["relevant_count"] == 1
    assert result["generation_id"] == "generation-1"
    assert result["corpus_version"] == "version-1"

    assert len(evaluator.calls) == 1
    assert evaluator.calls[0] == ("What is covered?", documents)

    cache_key = (
        "retrieval_judgments_session-1_generation-1_version-1"
    )
    assert dashboard_state[cache_key] == result


def test_get_retrieval_judgments_uses_cache(corpus):
    """Reuse valid judgments without another LLM evaluation."""
    # pylint: disable=protected-access,redefined-outer-name
    _, vector_store = corpus
    evaluator = MockEvaluator()

    stores = {
        "session_id": "session-1",
        "vector_store": vector_store,
    }

    comparison = {
        "question": "What is covered?",
        "generation_id": "generation-1",
    }

    first = helpers._get_retrieval_judgments(
        evaluator,
        stores,
        comparison,
        "generation-1",
        "version-1",
    )

    second = helpers._get_retrieval_judgments(
        evaluator,
        stores,
        comparison,
        "generation-1",
        "version-1",
    )

    assert first == second
    assert len(evaluator.calls) == 1


def test_get_retrieval_judgments_rejects_generation_mismatch(corpus):
    """Prevent comparison and judgments using different generations."""
    # pylint: disable=protected-access,redefined-outer-name
    _, vector_store = corpus

    with pytest.raises(ValueError, match="different corpus generations"):
        helpers._get_retrieval_judgments(
            MockEvaluator(),
            {
                "session_id": "session-1",
                "vector_store": vector_store,
            },
            {
                "question": "Test question",
                "generation_id": "generation-2",
            },
            "generation-1",
            "version-1",
        )


def test_get_retrieval_judgments_rejects_invalid_evaluator_result(
    dashboard_state,
    corpus,
):
    """Do not cache incomplete or invalid evaluator results."""
    # pylint: disable=protected-access,redefined-outer-name
    _, vector_store = corpus

    evaluator = MockEvaluator(
        relevant_ids=["unknown-chunk"],
    )

    with pytest.raises(ValueError, match="outside the indexed corpus"):
        helpers._get_retrieval_judgments(
            evaluator,
            {
                "session_id": "session-1",
                "vector_store": vector_store,
            },
            {
                "question": "Test question",
                "generation_id": "generation-1",
            },
            "generation-1",
            "version-1",
        )

    assert dashboard_state == {}


def test_calculate_retrieval_results_rejects_generation_mismatch():
    """Prevent metrics from combining different corpus generations."""
    # pylint: disable=protected-access,redefined-outer-name
    comparison = {
        "generation_id": "generation-1",
        "top_k": 5,
    }

    cached = {
        "generation_id": "generation-2",
        "relevant_ids": ["chunk-0"],
        "total_chunks": 3,
        "relevant_count": 1,
        "corpus_version": "version-1",
    }

    with pytest.raises(ValueError, match="different corpus generation"):
        helpers._calculate_retrieval_results(comparison, cached)
