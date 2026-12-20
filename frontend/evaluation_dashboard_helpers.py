
"""Evaluation and retrieval helpers for the Self-RAG dashboard."""

import inspect
import logging
import time

import streamlit as st

from backend.config import get_settings
from backend.evaluation import calculate_retrieval_metrics
from backend.retriever import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# General evaluation helpers
# ---------------------------------------------------------------------


def _invoke_evaluator(method, candidates: dict):
    """Call an evaluator method using only its supported parameters."""
    signature = inspect.signature(method)
    kwargs = {}

    for name, parameter in signature.parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        if name in candidates:
            kwargs[name] = candidates[name]
        elif parameter.default is inspect.Parameter.empty:
            raise ValueError(
                f"Cannot supply required evaluator parameter: {name}"
            )

    return method(**kwargs)


def _get_top_k() -> int:
    """Return the configured retrieval result count."""
    return int(get_settings().retrieval_top_k)


def _require_generation_id(generation_id: str | None) -> str:
    """Require an active generation to prevent legacy-index evaluation."""
    if not isinstance(generation_id, str) or not generation_id.strip():
        raise ValueError(
            "An active corpus generation ID is required for evaluation. "
            "Evaluation cannot fall back to the legacy session index."
        )

    return generation_id.strip()


def _format_latency(seconds: float) -> str:
    """Format retrieval latency in milliseconds."""
    return f"{seconds * 1000:.0f} ms"


def _format_score(value) -> str:
    """Format an evaluation score for display."""
    if value is None:
        return "—"

    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"

    return str(value)


def _extract_score_and_reason(result) -> tuple:
    """Extract a score and reason from an evaluator response."""
    if isinstance(result, dict):
        score = result.get("score", result.get("value"))
        reason = result.get("reason", result.get("explanation", ""))
        return score, reason

    if isinstance(result, (int, float)):
        return result, ""

    return None, str(result)


# ---------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------


def _retrieve_vector(
    vector_store,
    session_id: str,
    question: str,
    top_k: int,
    generation_id: str,
) -> dict:
    """Run vector retrieval against one pinned corpus generation."""
    generation_id = _require_generation_id(generation_id)
    start = time.perf_counter()

    documents = vector_store.similarity_search(
        session_id,
        question,
        k=top_k,
        generation_id=generation_id,
    )

    return {
        "documents": documents,
        "latency": time.perf_counter() - start,
        "document_count": len(documents),
        "generation_id": generation_id,
    }


def _retrieve_hybrid(
    stores: dict,
    session_id: str,
    question: str,
    top_k: int,
    generation_id: str,
) -> dict:
    """Run generation-pinned vector-keyword retrieval with RRF."""
    generation_id = _require_generation_id(generation_id)
    vector_store = stores["vector_store"]
    keyword_store = stores["keyword_store"]

    start = time.perf_counter()

    vector_documents = vector_store.similarity_search(
        session_id,
        question,
        k=top_k,
        generation_id=generation_id,
    )

    keyword_documents = keyword_store.keyword_search(
        session_id,
        question,
        k=top_k,
        generation_id=generation_id,
    )

    documents = reciprocal_rank_fusion(
        vector_documents,
        keyword_documents,
        k=60,
        limit=top_k,
    )

    return {
        "documents": documents,
        "latency": time.perf_counter() - start,
        "document_count": len(documents),
        "keyword_document_count": len(keyword_documents),
        "generation_id": generation_id,
    }


def _compare_retrieval(
    vector_store,
    keyword_store,
    session_id: str,
    question: str,
    generation_id: str,
) -> dict:
    """Compare Vector and Hybrid Search on the same corpus generation."""
    generation_id = _require_generation_id(generation_id)
    top_k = _get_top_k()

    stores = {
        "vector_store": vector_store,
        "keyword_store": keyword_store,
    }

    vector_result = _retrieve_vector(
        vector_store=vector_store,
        session_id=session_id,
        question=question,
        top_k=top_k,
        generation_id=generation_id,
    )

    hybrid_result = _retrieve_hybrid(
        stores=stores,
        session_id=session_id,
        question=question,
        top_k=top_k,
        generation_id=generation_id,
    )

    return {
        "question": question,
        "top_k": top_k,
        "generation_id": generation_id,
        "vector": vector_result,
        "hybrid": hybrid_result,
    }


# ---------------------------------------------------------------------
# Retrieval relevance evaluation
# ---------------------------------------------------------------------


def _is_valid_cached_retrieval_judgments(
    cached: dict,
    document_ids: list[str],
) -> bool:
    """Validate cached complete-corpus relevance judgments."""
    relevant_ids = cached.get("relevant_ids")

    return (
        isinstance(relevant_ids, list)
        and all(
            isinstance(document_id, str) and document_id.strip()
            for document_id in relevant_ids
        )
        and len(relevant_ids) == len(set(relevant_ids))
        and set(relevant_ids).issubset(set(document_ids))
        and isinstance(cached.get("total_chunks"), int)
        and not isinstance(cached.get("total_chunks"), bool)
        and cached.get("total_chunks") == len(document_ids)
        and isinstance(cached.get("relevant_count"), int)
        and not isinstance(cached.get("relevant_count"), bool)
        and cached.get("relevant_count") == len(relevant_ids)
    )


def _validate_retrieval_judgments(
    judgments: dict,
    document_ids: list[str],
) -> tuple[list[str], int, int]:
    """Validate evaluator output against the complete indexed corpus."""
    if not isinstance(judgments, dict):
        raise ValueError(
            "Evaluator must return a dictionary of chunk judgments."
        )

    relevant_ids = judgments.get("relevant_ids")

    if not isinstance(relevant_ids, list) or not all(
        isinstance(document_id, str) and document_id.strip()
        for document_id in relevant_ids
    ):
        raise ValueError(
            "Evaluator must return relevant_ids as a list of valid strings."
        )

    if len(relevant_ids) != len(set(relevant_ids)):
        raise ValueError(
            "Evaluator returned duplicate relevant document IDs."
        )

    if not set(relevant_ids).issubset(set(document_ids)):
        raise ValueError(
            "Evaluator returned relevant IDs outside the indexed corpus."
        )

    total_chunks = judgments.get("total_chunks")
    relevant_count = judgments.get("relevant_count")

    if (
        isinstance(total_chunks, bool)
        or not isinstance(total_chunks, int)
        or total_chunks != len(document_ids)
    ):
        raise ValueError(
            "Evaluator total_chunks does not match the complete corpus."
        )

    if (
        isinstance(relevant_count, bool)
        or not isinstance(relevant_count, int)
        or relevant_count != len(relevant_ids)
    ):
        raise ValueError(
            "Evaluator relevant_count does not match relevant_ids."
        )

    return relevant_ids, total_chunks, relevant_count


def _load_evaluation_corpus(
    vector_store,
    session_id: str,
    generation_id: str,
) -> tuple[list, list[str], tuple[str, ...]]:
    """Load and validate every chunk in the pinned corpus generation."""
    documents = vector_store.get_all_documents(
        session_id,
        generation_id=generation_id,
    )

    if not documents:
        raise ValueError(
            "No indexed document chunks are available in the active "
            f"corpus generation: {generation_id}"
        )

    document_ids = [
        document.metadata.get("document_id")
        for document in documents
    ]

    if any(
        not isinstance(document_id, str) or not document_id.strip()
        for document_id in document_ids
    ):
        raise ValueError(
            "Some indexed chunks are missing valid document IDs."
        )

    if len(document_ids) != len(set(document_ids)):
        raise ValueError(
            "The indexed corpus contains duplicate document IDs."
        )

    return documents, document_ids, tuple(sorted(document_ids))



def _get_retrieval_judgments(
    evaluator,
    stores: dict,
    comparison: dict,
    generation_id: str,
    corpus_version: str,
) -> dict:
    """Get cached LLM judgments or evaluate the pinned corpus generation."""
    generation_id = _require_generation_id(generation_id)

    if comparison.get("generation_id") != generation_id:
        raise ValueError(
            "Retrieval comparison and relevance judgments use "
            "different corpus generations."
        )

    session_id = stores["session_id"]

    all_documents, document_ids, corpus_signature = (
        _load_evaluation_corpus(
            stores["vector_store"],
            session_id,
            generation_id,
        )
    )

    cache_key = (
        f"retrieval_judgments_{session_id}_"
        f"{generation_id}_{corpus_version}"
    )

    cached = st.session_state.get(cache_key)

    if cached is not None:
        if (
            not isinstance(cached, dict)
            or not _is_valid_cached_retrieval_judgments(
                cached,
                document_ids,
            )
        ):
            st.session_state.pop(cache_key, None)
            cached = None

    if (
        cached is not None
        and cached.get("question") == comparison["question"]
        and cached.get("corpus_signature") == corpus_signature
        and cached.get("generation_id") == generation_id
        and cached.get("corpus_version") == corpus_version
    ):
        return cached

    judgments = evaluator.evaluate_chunk_relevance(
        question=comparison["question"],
        documents=all_documents,
    )

    relevant_ids, total_chunks, relevant_count = (
        _validate_retrieval_judgments(
            judgments,
            document_ids,
        )
    )

    cached = {
        "question": comparison["question"],
        "corpus_signature": corpus_signature,
        "generation_id": generation_id,
        "corpus_version": corpus_version,
        "relevant_ids": relevant_ids,
        "total_chunks": total_chunks,
        "relevant_count": relevant_count,
    }

    st.session_state[cache_key] = cached
    return cached


def _calculate_method_metrics(
    documents: list,
    relevant_ids: list[str],
    top_k: int,
    method_name: str,
) -> dict:
    """Calculate retrieval metrics for one retrieval method."""
    retrieved_ids = [
        document.metadata.get("document_id")
        for document in documents
    ]

    if any(not document_id for document_id in retrieved_ids):
        raise ValueError(
            f"{method_name} returned a chunk without a document ID."
        )

    return calculate_retrieval_metrics(
        retrieved_ids=retrieved_ids,
        relevant_ids=relevant_ids,
        k=top_k,
        candidate_set_complete=True,
    )


def _calculate_retrieval_results(
    comparison: dict,
    cached: dict,
) -> dict:
    """Calculate Vector and Hybrid retrieval metrics."""
    if comparison.get("generation_id") != cached.get("generation_id"):
        raise ValueError(
            "Cannot calculate metrics using judgments from a "
            "different corpus generation."
        )

    relevant_ids = cached["relevant_ids"]
    top_k = comparison["top_k"]

    vector_metrics = _calculate_method_metrics(
        documents=comparison["vector"]["documents"],
        relevant_ids=relevant_ids,
        top_k=top_k,
        method_name="Vector Search",
    )

    hybrid_metrics = _calculate_method_metrics(
        documents=comparison["hybrid"]["documents"],
        relevant_ids=relevant_ids,
        top_k=top_k,
        method_name="Hybrid Search",
    )

    return {
        "Vector Search": vector_metrics,
        "Hybrid Search": hybrid_metrics,
        "judged_total_chunks": cached["total_chunks"],
        "judged_relevant_count": cached["relevant_count"],
        "generation_id": cached["generation_id"],
        "corpus_version": cached["corpus_version"],
        "top_k": top_k,
    }


# ---------------------------------------------------------------------
# Answer evaluation
# ---------------------------------------------------------------------


def _build_evaluation_candidates(
    question: str,
    answer: str,
    reference_answer: str,
    contexts: list,
    context_text: str,
) -> dict:
    """Build compatible parameter names for evaluator methods."""
    return {
        "question": question,
        "query": question,
        "answer": answer,
        "generated_answer": answer,
        "response": answer,
        "reference": reference_answer,
        "reference_answer": reference_answer,
        "expected_answer": reference_answer,
        "ground_truth": reference_answer,
        "context": context_text,
        "contexts": contexts,
        "retrieved_context": context_text,
        "retrieved_contexts": contexts,
        "documents": contexts,
    }


def _evaluate_method(
    evaluator,
    method_name: str,
    candidates: dict,
):
    """Run one evaluator method."""
    method = getattr(evaluator, method_name, None)

    if not callable(method):
        return {
            "score": None,
            "reason": (
                f"Evaluator method '{method_name}' is unavailable."
            ),
        }

    try:
        return _invoke_evaluator(method, candidates)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Evaluation method failed: %s",
            method_name,
        )
        return {
            "score": None,
            "reason": f"Evaluation failed: {exc}",
        }


def _run_answer_evaluation(
    evaluator,
    question: str,
    answer: str,
    reference_answer: str,
    contexts: list,
) -> dict:
    """Run the three answer-quality evaluations."""
    context_text = "\n\n".join(contexts)

    candidates = _build_evaluation_candidates(
        question=question,
        answer=answer,
        reference_answer=reference_answer,
        contexts=contexts,
        context_text=context_text,
    )

    methods = [
        ("Answer Relevance", "evaluate_answer"),
        ("Faithfulness", "evaluate_faithfulness"),
        ("Context Relevance", "evaluate_context"),
    ]

    return {
        label: _evaluate_method(
            evaluator,
            method_name,
            candidates,
        )
        for label, method_name in methods
    }
