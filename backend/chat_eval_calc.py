"""Chat-specific answer and retrieval evaluation calculations."""

import logging
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

from backend.config import get_settings
from backend.evaluation import (
    EVALUATION_ERRORS,
    RAGEvaluator,
    calculate_retrieval_metrics,
)
from backend.llm_utils import create_chat_groq

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Chat evaluator initialization
# ---------------------------------------------------------------------


@lru_cache(maxsize=1)
def _get_chat_evaluator() -> RAGEvaluator:
    """Create Chat evaluators using API 4, API 5 and API 6."""
    return RAGEvaluator(
        evaluation_llm=create_chat_groq("evaluation"),
        chunk_evaluation_llm=create_chat_groq("chunk_evaluation"),
        chunk_evaluation_llm_2=create_chat_groq("chunk_evaluation_2"),
    )


# ---------------------------------------------------------------------
# Unavailable evaluation results
# ---------------------------------------------------------------------


def unavailable_chat_answer_evaluation(reason: str) -> dict:
    """Return a consistent result when Chat answer evaluation is unavailable."""
    return {
        "answer_relevance": {
            "score": None,
            "reason": reason,
        },
        "faithfulness": {
            "score": None,
            "reason": reason,
        },
        "context_relevance": {
            "score": None,
            "relevant_count": 0,
            "total_count": 0,
            "details": [],
        },
        "overall_score": None,
        "evaluation_status": "not_evaluated",
        "evaluation_error": reason,
    }


def unavailable_chat_retrieval_evaluation(reason: str) -> dict:
    """Return a consistent result when Chat retrieval evaluation is unavailable."""
    return {
        "precision_at_k": None,
        "recall_at_k": None,
        "mrr": None,
        "ndcg_at_k": None,
        "k": get_settings().retrieval_top_k,
        "relevant_count": None,
        "retrieved_count": 0,
        "evaluation_status": "not_evaluated",
        "evaluation_method": "LLM-judged chunk relevance",
        "reason": reason,
        "details": [],
    }


# ---------------------------------------------------------------------
# Cached answer-quality evaluation
# ---------------------------------------------------------------------


@lru_cache(maxsize=128)
def _cached_chat_answer_evaluation(
    question: str,
    answer: str,
    context: str,
) -> dict:
    """Evaluate and cache only valid Chat answer-quality results."""
    evaluator = _get_chat_evaluator()

    evaluation = evaluator.evaluate(
        question=question,
        answer=answer,
        contexts=[context] if context.strip() else [],
    )

    if not isinstance(evaluation, dict):
        raise TypeError(
            "The evaluator returned an invalid result."
        )

    required_fields = (
        "answer_relevance",
        "faithfulness",
        "context_relevance",
        "overall_score",
    )

    if any(field not in evaluation for field in required_fields):
        raise ValueError(
            "The evaluator returned an incomplete answer-quality result."
        )

    return evaluation


def evaluate_chat_answer(
    question: str,
    answer: str,
    context: str,
) -> dict:
    """Evaluate Chat answer relevance, faithfulness and context relevance."""
    if not isinstance(question, str) or not question.strip():
        return unavailable_chat_answer_evaluation(
            "A valid question was not available for evaluation."
        )

    if not isinstance(answer, str) or not answer.strip():
        return unavailable_chat_answer_evaluation(
            "No answer was available for evaluation."
        )

    if not isinstance(context, str):
        return unavailable_chat_answer_evaluation(
            "The retrieved context was invalid."
        )

    try:
        evaluation = _cached_chat_answer_evaluation(
            question.strip(),
            answer.strip(),
            context,
        )

        result = deepcopy(evaluation)
        result["evaluation_status"] = "evaluated"
        result["evaluation_error"] = None

        return result

    except EVALUATION_ERRORS:
        logger.exception(
            "Automatic Chat answer evaluation failed."
        )

        return unavailable_chat_answer_evaluation(
            "Automatic evaluation failed. The answer is still available."
        )


# ---------------------------------------------------------------------
# Cached chunk relevance evaluation
# ---------------------------------------------------------------------


@lru_cache(maxsize=128)
def _cached_chat_chunk_relevance(
    question: str,
    chunks: tuple[tuple[str, str], ...],
) -> dict:
    """Evaluate and cache candidate chunks using API 5 and API 6."""
    evaluator = _get_chat_evaluator()

    documents = [
        SimpleNamespace(
            metadata={"document_id": document_id},
            page_content=content,
        )
        for document_id, content in chunks
    ]

    return evaluator.evaluate_chunk_relevance(
        question=question,
        documents=documents,
    )


# ---------------------------------------------------------------------
# Retrieval document preparation
# ---------------------------------------------------------------------


def _get_document_data(document) -> tuple[str, str]:
    """Validate a document and return its ID and content."""
    metadata = getattr(document, "metadata", None)
    content = getattr(document, "page_content", None)

    if not isinstance(metadata, dict):
        raise ValueError(
            "A document has invalid metadata."
        )

    document_id = metadata.get("document_id")

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):
        raise ValueError(
            "A document is missing its document_id."
        )

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "A document has empty or invalid content."
        )

    return document_id.strip(), content.strip()


def _validate_retrieved_documents(
    retrieved_documents: list,
) -> list[str]:
    """Validate retrieved documents before corpus availability checks."""
    return [
        _get_document_data(document)[0]
        for document in retrieved_documents
    ]


def _prepare_candidate_chunks(
    candidate_documents: list,
) -> tuple[list[tuple[str, str]], set[str]]:
    """Prepare unique documents from the complete corpus candidate set."""
    candidate_chunks = []
    candidate_ids = set()

    for document in candidate_documents:
        document_id, content = _get_document_data(document)

        if document_id in candidate_ids:
            continue

        candidate_ids.add(document_id)
        candidate_chunks.append((document_id, content))

    if not candidate_chunks:
        raise ValueError(
            "No valid corpus candidate chunks were available."
        )

    return candidate_chunks, candidate_ids


def _prepare_retrieved_ids(
    retrieved_ids: list[str],
    candidate_ids: set[str],
) -> list[str]:
    """Preserve retrieved ranking and validate corpus membership."""
    missing_ids = set(retrieved_ids) - candidate_ids

    if missing_ids:
        raise ValueError(
            "Retrieved documents do not belong to the supplied "
            "corpus candidate set."
        )

    return retrieved_ids


# ---------------------------------------------------------------------
# Retrieval relevance judgments
# ---------------------------------------------------------------------


def _evaluate_candidate_relevance(
    question: str,
    candidate_chunks: list[tuple[str, str]],
    candidate_ids: set[str],
) -> dict:
    """Evaluate all corpus candidates and validate relevance judgments."""
    relevance_result = _cached_chat_chunk_relevance(
        question.strip(),
        tuple(candidate_chunks),
    )

    if not isinstance(relevance_result, dict):
        raise TypeError(
            "Chunk relevance evaluation returned an invalid result."
        )

    relevant_ids = relevance_result.get("relevant_ids")

    if not isinstance(relevant_ids, list):
        raise TypeError(
            "Chunk relevance evaluation returned invalid relevant IDs."
        )

    if not all(
        isinstance(document_id, str)
        for document_id in relevant_ids
    ):
        raise TypeError(
            "Chunk relevance evaluation returned non-string relevant IDs."
        )

    if not set(relevant_ids).issubset(candidate_ids):
        raise ValueError(
            "Chunk relevance evaluation returned IDs outside "
            "the supplied corpus candidate set."
        )

    return relevance_result


# ---------------------------------------------------------------------
# Retrieval metric calculation
# ---------------------------------------------------------------------


def _calculate_chat_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> dict:
    """Calculate retrieval metrics using complete corpus judgments."""
    settings = get_settings()

    return calculate_retrieval_metrics(
        retrieved_ids=retrieved_ids,
        relevant_ids=relevant_ids,
        k=settings.retrieval_top_k,
        candidate_set_complete=True,
    )


def _build_chat_retrieval_result(
    metrics: dict,
    retrieved_ids: list[str],
    relevance_result: dict,
) -> dict:
    """Build the successful Chat retrieval evaluation result."""
    return {
        **metrics,
        "retrieved_count": len(set(retrieved_ids)),
        "evaluation_status": "evaluated",
        "evaluation_method": (
            "LLM-judged corpus-level chunk relevance"
        ),
        "reason": (
            "API 5 and API 6 evaluated the complete corpus candidate set "
            "using parallel chunk relevance workers. Recall@K was "
            "calculated using all relevant corpus chunks, while ranking "
            "metrics use the retrieved documents in their original order."
        ),
        "details": relevance_result.get("details", []),
    }


def _failed_chat_retrieval_result(
    retrieved_documents: list,
) -> dict:
    """Build a failed Chat retrieval evaluation result."""
    result = unavailable_chat_retrieval_evaluation(
        "Retrieval relevance grading failed. "
        "Retrieval metrics could not be calculated reliably."
    )

    result["evaluation_status"] = "failed"
    result["retrieved_count"] = len(retrieved_documents)

    return result


# ---------------------------------------------------------------------
# Chat retrieval evaluation
# ---------------------------------------------------------------------


def evaluate_chat_retrieval(
    question: str,
    retrieved_documents: list,
    candidate_documents: list | None = None,
    cache_hit: bool = False,
) -> dict:
    """Evaluate corpus-level relevance and calculate ranked retrieval metrics."""
    if cache_hit:
        return unavailable_chat_retrieval_evaluation(
            "Retrieval was skipped because a semantic cache hit returned "
            "a previously generated answer. Original ranked documents "
            "were not available for evaluation."
        )

    if not isinstance(question, str) or not question.strip():
        return unavailable_chat_retrieval_evaluation(
            "A valid question was not available for relevance grading."
        )

    if (
        not isinstance(retrieved_documents, list)
        or not retrieved_documents
    ):
        return unavailable_chat_retrieval_evaluation(
            "No retrieved documents were available for relevance grading."
        )

    try:
        # Validate retrieved metadata and content first. Invalid retrieved
        # documents must be reported as failed even if the corpus is absent.
        retrieved_ids = _validate_retrieved_documents(
            retrieved_documents
        )

        if (
            not isinstance(candidate_documents, list)
            or not candidate_documents
        ):
            return unavailable_chat_retrieval_evaluation(
                "The complete corpus candidate documents were not available. "
                "Recall@K cannot be calculated reliably."
            )

        candidate_chunks, candidate_ids = _prepare_candidate_chunks(
            candidate_documents
        )

        retrieved_ids = _prepare_retrieved_ids(
            retrieved_ids,
            candidate_ids,
        )

        relevance_result = _evaluate_candidate_relevance(
            question=question,
            candidate_chunks=candidate_chunks,
            candidate_ids=candidate_ids,
        )

        relevant_ids = relevance_result["relevant_ids"]

        metrics = _calculate_chat_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
        )

        return _build_chat_retrieval_result(
            metrics=metrics,
            retrieved_ids=retrieved_ids,
            relevance_result=relevance_result,
        )

    except EVALUATION_ERRORS:
        logger.exception(
            "Automatic Chat retrieval evaluation failed."
        )

        return _failed_chat_retrieval_result(
            retrieved_documents
        )


# ---------------------------------------------------------------------
# Evaluation cache management
# ---------------------------------------------------------------------


def clear_chat_evaluation_cache() -> None:
    """Clear cached Chat answer and chunk evaluation results."""
    _cached_chat_answer_evaluation.cache_clear()
    _cached_chat_chunk_relevance.cache_clear()


def get_chat_evaluation_cache_info() -> dict:
    """Return cached Chat answer and chunk evaluation statistics."""
    answer_cache = (
        _cached_chat_answer_evaluation.cache_info()  # pylint: disable=no-value-for-parameter
    )

    chunk_cache = (
        _cached_chat_chunk_relevance.cache_info()  # pylint: disable=no-value-for-parameter
    )

    return {
        "answer_evaluation": {
            "hits": answer_cache.hits,
            "misses": answer_cache.misses,
            "max_size": answer_cache.maxsize,
            "current_size": answer_cache.currsize,
        },
        "chunk_relevance": {
            "hits": chunk_cache.hits,
            "misses": chunk_cache.misses,
            "max_size": chunk_cache.maxsize,
            "current_size": chunk_cache.currsize,
        },
    }
