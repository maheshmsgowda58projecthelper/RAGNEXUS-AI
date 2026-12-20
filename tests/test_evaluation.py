
"""Tests for RAG answer, faithfulness, and context evaluation."""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.evaluation import (
    RAGEvaluator,
    calculate_retrieval_metrics,
)


def make_llm(score="yes"):
    """Create a mock LLM that returns a configurable evaluation score."""
    response = json.dumps({
        "score": score,
        "reason": "Test evaluation result",
    })

    return RunnableLambda(
        lambda prompt: AIMessage(content=response)
    )


def test_evaluate_answer_positive():
    """Return a positive score for a relevant answer."""
    evaluator = RAGEvaluator(llm=make_llm("yes"))

    result = evaluator.evaluate_answer(
        "What is Python?",
        "Python is a programming language.",
    )

    assert result["score"] == 1
    assert result["reason"] == "Test evaluation result"


def test_evaluate_answer_negative():
    """Return a zero score for an irrelevant answer."""
    evaluator = RAGEvaluator(llm=make_llm("no"))

    result = evaluator.evaluate_answer(
        "What is Python?",
        "Python is a database.",
    )

    assert result["score"] == 0


def test_evaluate_faithfulness_positive():
    """Return a positive score for a faithful answer."""
    evaluator = RAGEvaluator(llm=make_llm("yes"))

    result = evaluator.evaluate_faithfulness(
        "Python is a programming language.",
        "Python is a programming language.",
    )

    assert result["score"] == 1


def test_evaluate_faithfulness_negative():
    """Return a zero score for an unfaithful answer."""
    evaluator = RAGEvaluator(llm=make_llm("no"))

    result = evaluator.evaluate_faithfulness(
        "Python is a database.",
        "Python is a programming language.",
    )

    assert result["score"] == 0


def test_evaluate_answer_handles_llm_error():
    """Propagate LLM failures during answer relevance evaluation."""

    def broken_response(prompt):
        """Simulate an unavailable LLM."""
        raise RuntimeError("LLM unavailable")

    evaluator = RAGEvaluator(
        llm=RunnableLambda(broken_response)
    )

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        evaluator.evaluate_answer(
            "What is Python?",
            "Python is a programming language.",
        )


def test_evaluate_faithfulness_handles_llm_error():
    """Propagate LLM failures during faithfulness evaluation."""

    def broken_response(prompt):
        """Simulate an unavailable LLM."""
        raise RuntimeError("LLM unavailable")

    evaluator = RAGEvaluator(
        llm=RunnableLambda(broken_response)
    )

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        evaluator.evaluate_faithfulness(
            "Python is a programming language.",
            "Python is a programming language.",
        )


def test_evaluate_context_all_relevant():
    """Score context as fully relevant when all documents are relevant."""
    evaluator = RAGEvaluator(llm=make_llm("yes"))

    result = evaluator.evaluate_context(
        "What is Python?",
        [
            "Python is a programming language.",
            "Python is widely used in data science.",
        ],
    )

    assert result["score"] == 1.0
    assert result["relevant_count"] == 2
    assert result["total_count"] == 2
    assert len(result["details"]) == 2


def test_evaluate_context_all_irrelevant():
    """Score context as irrelevant when no documents are relevant."""
    evaluator = RAGEvaluator(llm=make_llm("no"))

    result = evaluator.evaluate_context(
        "What is Python?",
        ["The weather is sunny.", "The car is red."],
    )

    assert result["score"] == 0.0
    assert result["relevant_count"] == 0
    assert result["total_count"] == 2


def test_evaluate_context_empty_list():
    """Return unavailable scores when no context is provided."""
    evaluator = RAGEvaluator(llm=make_llm())

    result = evaluator.evaluate_context(
        "What is Python?",
        [],
    )

    assert result == {
        "score": None,
        "relevant_count": 0,
        "total_count": 0,
        "details": [],
    }


def test_evaluate_without_context():
    """Exclude unavailable metrics from the overall score."""
    evaluator = RAGEvaluator(llm=make_llm("yes"))

    result = evaluator.evaluate(
        question="What is Python?",
        answer="Python is a programming language.",
    )

    assert result["answer_relevance"]["score"] == 1
    assert result["faithfulness"]["score"] is None
    assert result["context_relevance"]["score"] is None
    assert result["overall_score"] == 1.0


def test_evaluate_context_rejects_invalid_context():
    """Reject invalid context values before invoking the LLM."""
    evaluator = RAGEvaluator(llm=make_llm())

    with pytest.raises(ValueError, match="Context at index 0"):
        evaluator.evaluate_context(
            "What is Python?",
            [""],
        )


def test_evaluate_context_handles_llm_error():
    """Reject incomplete context evaluations."""

    def broken_response(prompt):
        """Simulate an unavailable LLM."""
        raise RuntimeError("LLM unavailable")

    evaluator = RAGEvaluator(
        llm=RunnableLambda(broken_response)
    )

    with pytest.raises(
        RuntimeError,
        match="Context evaluation was incomplete",
    ):
        evaluator.evaluate_context(
            "What is Python?",
            ["Python is a programming language."],
        )


def test_evaluate_complete():
    """Evaluate answer relevance, faithfulness, and context together."""
    evaluator = RAGEvaluator(llm=make_llm("yes"))

    result = evaluator.evaluate(
        question="What is Python?",
        answer="Python is a programming language.",
        contexts=["Python is a programming language."],
    )

    assert result["question"] == "What is Python?"
    assert result["answer"] == "Python is a programming language."
    assert result["answer_relevance"]["score"] == 1
    assert result["faithfulness"]["score"] == 1
    assert result["context_relevance"]["score"] == 1.0
    assert result["overall_score"] == 1.0


def test_evaluate_rejects_empty_question():
    """Reject evaluation requests with an empty question."""
    evaluator = RAGEvaluator(llm=make_llm())

    with pytest.raises(ValueError, match="Question must not be empty"):
        evaluator.evaluate(
            question=" ",
            answer="Python is a language.",
        )


def test_evaluate_rejects_empty_answer():
    """Reject evaluation requests with an empty answer."""
    evaluator = RAGEvaluator(llm=make_llm())

    with pytest.raises(ValueError, match="Answer must not be empty"):
        evaluator.evaluate(
            question="What is Python?",
            answer=" ",
        )


def test_evaluate_dataset():
    """Evaluate multiple examples and calculate aggregate scores."""
    evaluator = RAGEvaluator(llm=make_llm("yes"))

    examples = [
        {
            "question": "What is Python?",
            "answer": "Python is a programming language.",
            "contexts": ["Python is a programming language."],
        },
        {
            "question": "What is Java?",
            "answer": "Java is a programming language.",
            "contexts": ["Java is a programming language."],
        },
    ]

    result = evaluator.evaluate_dataset(examples)

    assert result["total_examples"] == 2
    assert result["evaluated_examples"] == 2
    assert result["failed_examples"] == 0
    assert result["average_answer_relevance"] == 1.0
    assert result["average_faithfulness"] == 1.0
    assert result["average_context_relevance"] == 1.0
    assert result["average_overall_score"] == 1.0
    assert len(result["results"]) == 2


def test_evaluate_dataset_rejects_empty_dataset():
    """Reject dataset evaluation when no examples are provided."""
    evaluator = RAGEvaluator(llm=make_llm())

    with pytest.raises(ValueError, match="dataset must not be empty"):
        evaluator.evaluate_dataset([])


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_calculate_retrieval_metrics_rejects_invalid_k(k):
    """Reject invalid Top-K values."""
    with pytest.raises(ValueError, match="positive integer"):
        calculate_retrieval_metrics(
            retrieved_ids=["a"],
            relevant_ids=["a"],
            k=k,
        )


def test_calculate_retrieval_metrics():
    """Calculate retrieval metrics using ranked relevant documents."""
    result = calculate_retrieval_metrics(
        retrieved_ids=["a", "b", "c", "d"],
        relevant_ids=["a", "c"],
        k=4,
    )

    assert result == {
        "precision_at_k": 0.5,
        "recall_at_k": None,
        "mrr": 1.0,
        "ndcg_at_k": 0.9197,
        "k": 4,
        "relevant_count": 2,
    }


def test_calculate_retrieval_metrics_without_judgments():
    """Return unavailable metrics when relevance labels are missing."""
    result = calculate_retrieval_metrics(
        retrieved_ids=["a", "b"],
        relevant_ids=None,
        k=2,
    )

    assert result["precision_at_k"] is None
    assert result["recall_at_k"] is None
    assert result["mrr"] is None
    assert result["ndcg_at_k"] is None


def test_calculate_retrieval_metrics_with_no_relevant_documents():
    """Handle a judged corpus with no relevant documents."""
    result = calculate_retrieval_metrics(
        retrieved_ids=["a", "b"],
        relevant_ids=[],
        k=2,
    )

    assert result["precision_at_k"] == 0.0
    assert result["recall_at_k"] is None
    assert result["mrr"] == 0.0
    assert result["ndcg_at_k"] == 0.0
