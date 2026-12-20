"""Tests for automatic answer and retrieval evaluation in Chat."""

from types import SimpleNamespace

import pytest

from backend import chat_eval_calc as chat_evaluation


@pytest.fixture(autouse=True)
def clear_chat_evaluation_caches():
    """Keep Chat evaluation tests independent."""
    chat_evaluation.clear_chat_evaluation_cache()
    chat_evaluation._get_chat_evaluator.cache_clear()  # pylint: disable=protected-access

    yield

    chat_evaluation.clear_chat_evaluation_cache()
    chat_evaluation._get_chat_evaluator.cache_clear()  # pylint: disable=protected-access


class MockEvaluator:
    """Provide predictable responses for chat evaluation tests."""

    def __init__(
        self,
        evaluation=None,
        relevant_ids=None,
        error=None,
    ):
        self.evaluation = evaluation or {
            "answer_relevance": {
                "score": 1,
                "reason": "Relevant answer",
            },
            "faithfulness": {
                "score": 1,
                "reason": "Faithful answer",
            },
            "context_relevance": {
                "score": 1.0,
                "relevant_count": 1,
                "total_count": 1,
                "details": [],
            },
            "overall_score": 1.0,
        }
        self.relevant_ids = (
            ["doc-1"] if relevant_ids is None else relevant_ids
        )
        self.error = error
        self.answer_calls = []
        self.retrieval_calls = []

    def evaluate(self, **kwargs):
        """Return a configured answer-quality evaluation."""
        self.answer_calls.append(kwargs)

        if self.error:
            raise self.error

        return self.evaluation

    def evaluate_chunk_relevance(self, question, documents):
        """Return configured document relevance judgments."""
        self.retrieval_calls.append({
            "question": question,
            "documents": documents,
        })

        if self.error:
            raise self.error

        return {
            "relevant_ids": self.relevant_ids,
            "details": [
                {
                    "document_id": "doc-1",
                    "relevant": True,
                }
            ],
        }


def make_document(document_id="doc-1", content=None):
    """Create a document with valid retrieval metadata."""
    return SimpleNamespace(
        page_content=(
            content or "Python is a programming language."
        ),
        metadata={"document_id": document_id},
    )


def make_candidate_documents():
    """Create the complete corpus candidate set for retrieval tests."""
    return [
        make_document("doc-1"),
        make_document(
            "doc-2",
            "Python supports object-oriented programming.",
        ),
        make_document(
            "doc-3",
            "This document discusses an unrelated topic.",
        ),
    ]


def patch_evaluator(monkeypatch, evaluator):
    """Replace the cached evaluator factory for a test."""
    monkeypatch.setattr(
        chat_evaluation,
        "_get_chat_evaluator",
        lambda: evaluator,
    )


def patch_settings(monkeypatch):
    """Provide deterministic retrieval settings."""
    monkeypatch.setattr(
        chat_evaluation,
        "get_settings",
        lambda: SimpleNamespace(retrieval_top_k=5),
    )


def test_unavailable_chat_answer_evaluation():
    """Return a consistent unavailable answer evaluation."""
    result = chat_evaluation.unavailable_chat_answer_evaluation(
        "Evaluation unavailable."
    )

    assert result["answer_relevance"]["score"] is None
    assert result["faithfulness"]["score"] is None
    assert result["context_relevance"]["score"] is None
    assert result["context_relevance"]["relevant_count"] == 0
    assert result["context_relevance"]["total_count"] == 0
    assert not result["context_relevance"]["details"]
    assert result["overall_score"] is None
    assert result["evaluation_status"] == "not_evaluated"
    assert result["evaluation_error"] == "Evaluation unavailable."


def test_unavailable_chat_retrieval_evaluation(monkeypatch):
    """Return a consistent unavailable retrieval evaluation."""
    patch_settings(monkeypatch)

    result = chat_evaluation.unavailable_chat_retrieval_evaluation(
        "Retrieval unavailable."
    )

    assert result["precision_at_k"] is None
    assert result["recall_at_k"] is None
    assert result["mrr"] is None
    assert result["ndcg_at_k"] is None
    assert result["k"] == 5
    assert result["relevant_count"] is None
    assert result["retrieved_count"] == 0
    assert result["evaluation_status"] == "not_evaluated"
    assert result["evaluation_method"] == "LLM-judged chunk relevance"
    assert result["reason"] == "Retrieval unavailable."
    assert not result["details"]


def test_evaluate_chat_answer_success(monkeypatch):
    """Return all answer-quality metrics after successful evaluation."""
    evaluator = MockEvaluator()
    patch_evaluator(monkeypatch, evaluator)

    result = chat_evaluation.evaluate_chat_answer(
        question="What is Python?",
        answer="Python is a programming language.",
        context="Python is a programming language.",
    )

    assert result["answer_relevance"]["score"] == 1
    assert result["faithfulness"]["score"] == 1
    assert result["context_relevance"]["score"] == 1.0
    assert result["overall_score"] == 1.0
    assert result["evaluation_status"] == "evaluated"
    assert result["evaluation_error"] is None

    assert len(evaluator.answer_calls) == 1
    assert evaluator.answer_calls[0]["question"] == "What is Python?"
    assert evaluator.answer_calls[0]["contexts"] == [
        "Python is a programming language."
    ]


def test_evaluate_chat_answer_without_context(monkeypatch):
    """Evaluate answer quality without providing context."""
    evaluator = MockEvaluator()
    patch_evaluator(monkeypatch, evaluator)

    result = chat_evaluation.evaluate_chat_answer(
        question="What is Python?",
        answer="Python is a programming language.",
        context="",
    )

    assert result["evaluation_status"] == "evaluated"
    assert not evaluator.retrieval_calls


@pytest.mark.parametrize("answer", ["", " ", None, 123])
def test_evaluate_chat_answer_without_valid_answer(answer, monkeypatch):
    """Skip evaluation when the answer is empty or invalid."""

    def unexpected_evaluator():
        """Fail if evaluation is attempted."""
        raise AssertionError("Evaluator should not be called.")

    monkeypatch.setattr(
        chat_evaluation,
        "_get_chat_evaluator",
        unexpected_evaluator,
    )

    result = chat_evaluation.evaluate_chat_answer(
        question="What is Python?",
        answer=answer,
        context="Python is a programming language.",
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["overall_score"] is None
    assert result["evaluation_error"] == (
        "No answer was available for evaluation."
    )


def test_evaluate_chat_answer_handles_evaluator_error(monkeypatch):
    """Keep the chat answer available when evaluation raises an error."""
    evaluator = MockEvaluator(
        error=RuntimeError("LLM unavailable")
    )
    patch_evaluator(monkeypatch, evaluator)

    result = chat_evaluation.evaluate_chat_answer(
        question="What is Python?",
        answer="Python is a programming language.",
        context="Python is a programming language.",
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["overall_score"] is None
    assert result["evaluation_error"] == (
        "Automatic evaluation failed. The answer is still available."
    )


def test_evaluate_chat_answer_rejects_invalid_result(monkeypatch):
    """Reject an evaluator result that is not a dictionary."""
    evaluator = MockEvaluator()
    evaluator.evaluate = lambda **kwargs: None
    patch_evaluator(monkeypatch, evaluator)

    result = chat_evaluation.evaluate_chat_answer(
        question="What is Python?",
        answer="Python is a programming language.",
        context="",
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["overall_score"] is None


def test_evaluate_chat_answer_rejects_incomplete_result(monkeypatch):
    """Reject an answer evaluation missing required metrics."""
    evaluator = MockEvaluator(
        evaluation={
            "answer_relevance": {"score": 1},
            "faithfulness": {"score": 1},
        }
    )
    patch_evaluator(monkeypatch, evaluator)

    result = chat_evaluation.evaluate_chat_answer(
        question="What is Python?",
        answer="Python is a programming language.",
        context="",
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["overall_score"] is None


def test_evaluate_chat_retrieval_success(monkeypatch):
    """Calculate metrics using relevance judgments for the complete corpus."""
    evaluator = MockEvaluator(relevant_ids=["doc-1"])
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    retrieved_documents = [
        make_document("doc-1"),
        make_document("doc-2"),
    ]
    candidate_documents = make_candidate_documents()

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=retrieved_documents,
        candidate_documents=candidate_documents,
    )

    assert result["precision_at_k"] == 0.2
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
    assert result["k"] == 5
    assert result["relevant_count"] == 1
    assert result["retrieved_count"] == 2
    assert result["evaluation_status"] == "evaluated"
    assert (
        result["evaluation_method"]
        == "LLM-judged corpus-level chunk relevance"
    )
    assert len(result["details"]) == 1

    assert len(evaluator.retrieval_calls) == 1
    assert evaluator.retrieval_calls[0]["question"] == "What is Python?"

    judged_documents = evaluator.retrieval_calls[0]["documents"]

    assert len(judged_documents) == len(candidate_documents)
    assert [
        document.metadata["document_id"]
        for document in judged_documents
    ] == ["doc-1", "doc-2", "doc-3"]


def test_evaluate_chat_retrieval_cache_hit(monkeypatch):
    """Skip retrieval evaluation when a semantic cache hit occurs."""

    def unexpected_evaluator():
        """Fail if retrieval evaluation is attempted."""
        raise AssertionError("Evaluator should not be called.")

    monkeypatch.setattr(
        chat_evaluation,
        "_get_chat_evaluator",
        unexpected_evaluator,
    )
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document()],
        candidate_documents=make_candidate_documents(),
        cache_hit=True,
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["retrieved_count"] == 0
    assert result["precision_at_k"] is None
    assert "semantic cache hit" in result["reason"]


@pytest.mark.parametrize("documents", [None, [], "invalid"])
def test_evaluate_chat_retrieval_without_documents(documents, monkeypatch):
    """Return unavailable metrics when retrieved documents are missing."""

    def unexpected_evaluator():
        """Fail if retrieval evaluation is attempted."""
        raise AssertionError("Evaluator should not be called.")

    monkeypatch.setattr(
        chat_evaluation,
        "_get_chat_evaluator",
        unexpected_evaluator,
    )
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=documents,
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["retrieved_count"] == 0
    assert result["precision_at_k"] is None


def test_evaluate_chat_retrieval_without_complete_corpus(monkeypatch):
    """Do not calculate Recall@K without the complete corpus."""

    def unexpected_evaluator():
        """Fail if retrieval evaluation is attempted."""
        raise AssertionError("Evaluator should not be called.")

    monkeypatch.setattr(
        chat_evaluation,
        "_get_chat_evaluator",
        unexpected_evaluator,
    )
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[
            make_document("doc-1"),
            make_document("doc-2"),
        ],
        candidate_documents=None,
    )

    assert result["evaluation_status"] == "not_evaluated"
    assert result["precision_at_k"] is None
    assert result["recall_at_k"] is None
    assert "complete corpus candidate documents" in result["reason"]


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        {},
        {"document_id": ""},
        {"document_id": None},
        {"document_id": 123},
    ],
)
def test_evaluate_chat_retrieval_rejects_invalid_metadata(
    metadata,
    monkeypatch,
):
    """Reject retrieved documents without valid document identifiers."""
    evaluator = MockEvaluator()
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    document = SimpleNamespace(
        page_content="Python is a programming language.",
        metadata=metadata,
    )

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[document],
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None
    assert not evaluator.retrieval_calls


def test_evaluate_chat_retrieval_rejects_invalid_candidate_metadata(
    monkeypatch,
):
    """Reject corpus candidates without valid document identifiers."""
    evaluator = MockEvaluator()
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    invalid_candidate = SimpleNamespace(
        page_content="Invalid candidate content.",
        metadata={},
    )

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document()],
        candidate_documents=[make_document(), invalid_candidate],
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None
    assert not evaluator.retrieval_calls


def test_evaluate_chat_retrieval_rejects_retrieved_document_outside_corpus(
    monkeypatch,
):
    """Reject retrieved IDs that are not part of the supplied corpus."""
    evaluator = MockEvaluator()
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document("unknown-doc")],
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None
    assert not evaluator.retrieval_calls


def test_evaluate_chat_retrieval_rejects_invalid_relevance_result(
    monkeypatch,
):
    """Reject relevance results that do not contain a list of IDs."""
    evaluator = MockEvaluator()
    evaluator.evaluate_chunk_relevance = lambda **kwargs: {
        "relevant_ids": "doc-1",
        "details": [],
    }
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document()],
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None


def test_evaluate_chat_retrieval_rejects_non_string_relevant_ids(
    monkeypatch,
):
    """Reject relevance judgments containing non-string identifiers."""
    evaluator = MockEvaluator(relevant_ids=["doc-1", 123])
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document()],
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None


def test_evaluate_chat_retrieval_rejects_relevant_id_outside_corpus(
    monkeypatch,
):
    """Reject relevance judgments referencing unknown corpus IDs."""
    evaluator = MockEvaluator(relevant_ids=["unknown-doc"])
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document()],
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None


def test_evaluate_chat_retrieval_handles_evaluator_error(monkeypatch):
    """Return failed retrieval metrics when relevance grading raises."""
    evaluator = MockEvaluator(
        error=RuntimeError("LLM unavailable")
    )
    patch_evaluator(monkeypatch, evaluator)
    patch_settings(monkeypatch)

    result = chat_evaluation.evaluate_chat_retrieval(
        question="What is Python?",
        retrieved_documents=[make_document()],
        candidate_documents=make_candidate_documents(),
    )

    assert result["evaluation_status"] == "failed"
    assert result["retrieved_count"] == 1
    assert result["precision_at_k"] is None
    assert "grading failed" in result["reason"]
