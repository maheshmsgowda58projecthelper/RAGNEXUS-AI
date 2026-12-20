
"""Chat-specific evaluation orchestration and frontend adapter."""

import logging

import streamlit as st

from backend.chat_eval_calc import (
    clear_chat_evaluation_cache,
    evaluate_chat_answer,
    evaluate_chat_retrieval as _evaluate_chat_retrieval,
    get_chat_evaluation_cache_info,
    unavailable_chat_answer_evaluation,
    unavailable_chat_retrieval_evaluation,
)

logger = logging.getLogger(__name__)

ANSWER_EVALUATION_METRICS = (
    ("answer_relevance", "Answer relevance"),
    ("faithfulness", "Faithfulness"),
    ("context_relevance", "Context relevance"),
)

RETRIEVAL_EVALUATION_METRICS = (
    ("precision_at_k", "Precision@K"),
    ("recall_at_k", "Recall@K"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "NDCG@K"),
)


def evaluate_chat_retrieval(
    question: str,
    retrieved_documents: list,
    candidate_documents: list | None = None,
    cache_hit: bool = False,
) -> dict:
    """Forward Chat retrieval evaluation to the backend calculation module."""
    return _evaluate_chat_retrieval(
        question=question,
        retrieved_documents=retrieved_documents,
        candidate_documents=candidate_documents,
        cache_hit=cache_hit,
    )


def _is_semantic_cache_hit(result: dict) -> bool:
    """Recognize a semantic cache hit from either result indicator."""
    return (
        result.get("cache_hit") is True
        or result.get("cache_status") == "HIT"
    )


def _get_cached_evaluations(
    result: dict,
) -> tuple[dict, dict]:
    """Restore evaluation results from a cached RAG response."""
    answer_evaluation = result.get(
        "answer_quality_evaluation"
    )
    retrieval_evaluation = result.get(
        "retrieval_evaluation"
    )

    if not isinstance(answer_evaluation, dict):
        answer_evaluation = unavailable_chat_answer_evaluation(
            "This cached answer predates stored answer-quality evaluations."
        )

    if not isinstance(retrieval_evaluation, dict):
        retrieval_evaluation = unavailable_chat_retrieval_evaluation(
            "This cached answer predates stored retrieval-quality evaluations."
        )

    return (
        answer_evaluation,
        retrieval_evaluation,
    )


def _load_candidate_documents(
    session_id: str,
    corpus_generation: str | None,
    vector_store,
) -> list:
    """Load the complete pinned corpus for retrieval evaluation."""
    if not corpus_generation:
        logger.warning(
            "Retrieval evaluation unavailable because the RAG "
            "response did not include its corpus generation."
        )
        return []

    if vector_store is None:
        logger.warning(
            "Retrieval evaluation unavailable because the vector "
            "store was not provided."
        )
        return []

    try:
        with st.spinner(
            "Loading the active corpus for retrieval evaluation..."
        ):
            candidate_documents = vector_store.get_all_documents(
                session_id,
                generation_id=corpus_generation,
            )

        if not isinstance(candidate_documents, list):
            logger.warning(
                "The vector store returned an invalid candidate corpus "
                "for session %s and generation %s.",
                session_id,
                corpus_generation,
            )
            return []

        return candidate_documents

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Could not load corpus generation %s for session %s.",
            corpus_generation,
            session_id,
        )
        return []

def _persist_chat_evaluations(
    semantic_cache,
    session_id: str,
    question: str,
    result: dict,
    evaluations: dict,
) -> None:
    """Persist evaluation results to the matching semantic-cache entry."""
    corpus_version = result.get("corpus_version")

    if (
        semantic_cache is None
        or result.get("cache_stored") is not True
    ):
        return

    if corpus_version is None:
        logger.warning(
            "Evaluation results were not cached because the RAG response "
            "did not include its pinned corpus version."
        )
        return

    try:
        updated = semantic_cache.update_response(
            session_id=session_id,
            question=question,
            updates=evaluations,
            corpus_version=corpus_version,
        )

        if not updated:
            logger.info(
                "Evaluation results were not added to semantic cache. "
                "No matching cache entry was found."
            )

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Could not save evaluation results to semantic cache."
        )

def evaluate_chat_response(
    question: str,
    result: dict,
    semantic_cache,
    session_id: str,
    vector_store,
) -> tuple[dict, dict]:
    """Restore cached evaluations or evaluate and save results after a MISS."""
    if _is_semantic_cache_hit(result):
        logger.info(
            "Restoring saved evaluation results for semantic cache HIT."
        )
        return _get_cached_evaluations(result)

    answer = result.get("answer", "")
    context = (
        result.get("context")
        or result.get("retrieved_context")
        or ""
    )

    with st.spinner(
        "Calculating answer quality metrics..."
    ):
        answer_evaluation = evaluate_chat_answer(
            question=question,
            answer=answer,
            context=context,
        )

    candidate_documents = _load_candidate_documents(
        session_id=session_id,
        corpus_generation=result.get("corpus_generation"),
        vector_store=vector_store,
    )

    with st.spinner(
        "Calculating retrieval quality metrics..."
    ):
        retrieval_evaluation = evaluate_chat_retrieval(
            question=question,
            retrieved_documents=result.get(
                "retrieved_documents",
                [],
            ),
            candidate_documents=candidate_documents,
        )

    _persist_chat_evaluations(
        semantic_cache=semantic_cache,
        session_id=session_id,
        question=question,
        result=result,
        evaluations={
            "answer_quality_evaluation": answer_evaluation,
            "retrieval_evaluation": retrieval_evaluation,
        },
    )

    return (
        answer_evaluation,
        retrieval_evaluation,
    )

def _format_evaluation_score(score) -> str:
    """Format normalized evaluation scores as percentages."""
    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
    ):
        return "N/A"

    return f"{score * 100:.1f}%"

def _render_evaluation_metric(
    label: str,
    value,
) -> None:
    """Render one evaluation metric and its normalized score."""
    if isinstance(value, dict):
        score = value.get("score")
        reason = value.get("reason")
    else:
        score = value
        reason = None

    st.metric(
        label,
        _format_evaluation_score(score),
    )

    if isinstance(reason, str) and reason.strip():
        st.caption(reason)

def _render_answer_quality_evaluation(
    evaluation: dict,
) -> None:
    """Display answer relevance, faithfulness and context relevance."""
    if not isinstance(evaluation, dict) or not evaluation:
        return

    status = evaluation.get(
        "evaluation_status",
        "evaluated",
    )

    with st.expander(
        "Answer Quality Evaluation",
        expanded=False,
    ):
        if status != "evaluated":
            message = (
                evaluation.get("evaluation_error")
                or evaluation.get("reason")
                or "Answer quality evaluation is unavailable."
            )
            st.info(message)
            return

        columns = st.columns(4)

        for column, (metric_key, label) in zip(
            columns,
            ANSWER_EVALUATION_METRICS,
        ):
            with column:
                _render_evaluation_metric(
                    label,
                    evaluation.get(metric_key),
                )

        with columns[3]:
            _render_evaluation_metric(
                "Overall score",
                evaluation.get("overall_score"),
            )

def _render_retrieval_evaluation_status(evaluation: dict) -> bool:
    """Display an unavailable retrieval evaluation and return its status."""
    status = evaluation.get(
        "evaluation_status",
        "not_evaluated",
    )

    if status == "evaluated":
        return True

    message = (
        evaluation.get("reason")
        or "Retrieval quality evaluation is unavailable."
    )

    if status == "failed":
        st.warning(message)
    else:
        st.info(message)

    return False

def _render_retrieval_metrics(evaluation: dict) -> None:
    """Display retrieval metric scores."""
    k = evaluation.get("k")

    if isinstance(k, int) and not isinstance(k, bool):
        st.caption(f"Evaluation cutoff: K = {k}")

    columns = st.columns(4)

    for column, (metric_key, label) in zip(
        columns,
        RETRIEVAL_EVALUATION_METRICS,
    ):
        with column:
            _render_evaluation_metric(
                label,
                evaluation.get(metric_key),
            )

def _render_retrieval_metadata(evaluation: dict) -> None:
    """Display retrieval evaluation corpus and method information."""
    relevant_count = evaluation.get("relevant_count")
    retrieved_count = evaluation.get("retrieved_count")

    if (
        isinstance(relevant_count, int)
        and isinstance(retrieved_count, int)
    ):
        st.caption(
            f"Relevant chunks in corpus: {relevant_count} · "
            f"Retrieved chunks: {retrieved_count}"
        )

    evaluation_method = evaluation.get("evaluation_method")

    if isinstance(evaluation_method, str) and evaluation_method:
        st.caption(f"Evaluation method: {evaluation_method}")

def _render_chunk_relevance_judgments(details: list) -> None:
    """Display individual chunk relevance judgments."""
    with st.expander(
        "Chunk relevance judgments",
        expanded=False,
    ):
        for index, detail in enumerate(details, start=1):
            if not isinstance(detail, dict):
                continue

            relevant = detail.get("relevant")

            relevance_labels = {
                True: "Relevant",
                False: "Not relevant",
                None: "Not judged",
            }
            relevance_label = relevance_labels.get(
                relevant,
                "Not judged",
            )

            st.markdown(
                f"**Chunk {index}: {relevance_label}**"
            )

            reason = detail.get("reason")

            if isinstance(reason, str) and reason.strip():
                st.caption(reason)

def _render_retrieval_quality_evaluation(
    evaluation: dict,
) -> None:
    """Display retrieval metrics and chunk-level relevance judgments."""
    if not isinstance(evaluation, dict) or not evaluation:
        return

    with st.expander(
        "Retrieval Quality Evaluation",
        expanded=False,
    ):
        if not _render_retrieval_evaluation_status(evaluation):
            return

        _render_retrieval_metrics(evaluation)
        _render_retrieval_metadata(evaluation)

        details = evaluation.get("details", [])

        if isinstance(details, list) and details:
            _render_chunk_relevance_judgments(details)

def render_chat_evaluations(
    answer_evaluation: dict,
    retrieval_evaluation: dict,
) -> None:
    """Render answer-quality and retrieval-quality evaluations."""
    _render_answer_quality_evaluation(answer_evaluation)
    _render_retrieval_quality_evaluation(retrieval_evaluation)

__all__ = [
    "clear_chat_evaluation_cache",
    "evaluate_chat_answer",
    "evaluate_chat_retrieval",
    "evaluate_chat_response",
    "get_chat_evaluation_cache_info",
    "render_chat_evaluations",
    "unavailable_chat_answer_evaluation",
    "unavailable_chat_retrieval_evaluation",
]
