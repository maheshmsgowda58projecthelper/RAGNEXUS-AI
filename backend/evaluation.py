
"""Evaluation utilities for the Self-RAG knowledge graph system."""

import json
import logging
from math import log2
from statistics import mean

from groq import APIError

from backend.evaluation_helpers import (
    _validate_chunk_judgments,
    evaluate_chunk_relevance as _evaluate_chunks,
)
from backend.llm_utils import (
    create_chat_groq,
    invoke_prompt,
    parse_json_object as _parse_json,
    response_text as _response_text,
)
from backend.prompts import (
    BATCH_CHUNK_RELEVANCE_PROMPT,
    CHAT_ANSWER_RELEVANCE_EVALUATION_PROMPT,
    CHAT_CONTEXT_RELEVANCE_EVALUATION_PROMPT,
    CHAT_FAITHFULNESS_EVALUATION_PROMPT,
    COMBINED_ANSWER_EVALUATION_PROMPT,
)

logger = logging.getLogger(__name__)

EVALUATION_ERRORS = (
    APIError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    OSError,
    AttributeError,
    IndexError,
)

_SCORE_TOLERANCE = 1e-9
_DEFAULT_CHUNK_BATCH_SIZE = 10


def _score(result: dict) -> bool:
    """Determine whether a binary evaluation result is positive."""
    return str(result.get("score", "")).strip().lower() == "yes"


def _numeric_score(result: dict) -> float:
    """Parse and normalize a numerical evaluation score to 0.0–1.0."""
    raw_score = result.get("score")

    if isinstance(raw_score, bool):
        return float(raw_score)

    if isinstance(raw_score, str):
        normalized = raw_score.strip().lower()

        if normalized == "yes":
            return 1.0

        if normalized == "no":
            return 0.0

        try:
            raw_score = float(normalized)
        except ValueError as exc:
            raise ValueError(
                "Evaluation response must contain a numerical score."
            ) from exc

    if not isinstance(raw_score, (int, float)):
        raise TypeError("Evaluation score must be a number.")

    numeric_score = float(raw_score)

    if not 0.0 <= numeric_score <= 100.0:
        raise ValueError("Evaluation score must be between 0 and 100.")

    if numeric_score > 1.0:
        numeric_score /= 100.0

    return round(numeric_score, 4)


def _validate_text(value: str, field_name: str) -> None:
    """Validate that an evaluation input is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must not be empty.")


def _validate_contexts(contexts: list[str]) -> None:
    """Validate that contexts are a list of non-empty strings."""
    if not isinstance(contexts, list):
        raise TypeError("Contexts must be a list.")

    for index, context in enumerate(contexts):
        _validate_text(context, f"Context at index {index}")


def _calculate_average(
    scores: list[int | float],
) -> float | None:
    """Calculate an average when at least one score is available."""
    if not scores:
        return None

    return round(mean(scores), 3)


def _parse_evaluation_response(response) -> dict:
    """Parse an LLM evaluation response into a JSON object."""
    return _parse_json(
        _response_text(response),
        invalid_json_message="Evaluation response is not valid JSON.",
        invalid_object_message="Evaluation response must be a JSON object.",
        catch_fallback_error=True,
    )


def _parse_metric_result(result: dict, metric_name: str) -> dict:
    """Validate and normalize one combined evaluation metric."""
    metric = result.get(metric_name)

    if not isinstance(metric, dict):
        raise ValueError(
            f"Evaluation response is missing '{metric_name}'."
        )

    return {
        "score": _numeric_score(metric),
        "reason": str(metric.get("reason", "")).strip(),
    }


def _evaluate_numeric_prompt(
    prompt,
    llm,
    values: dict,
) -> dict:
    """Run a numerical evaluation prompt and return its score and reason."""
    response = invoke_prompt(prompt, llm, values)
    result = _parse_evaluation_response(response)

    return {
        "score": _numeric_score(result),
        "reason": str(result.get("reason", "")).strip(),
    }


def _evaluate_chunk_batch(
    question: str,
    batch: list[dict],
    llm,
    start: int,
) -> dict[str, dict]:
    """Evaluate and validate one batch of chunks."""
    expected_ids = {
        chunk["chunk_id"]
        for chunk in batch
    }

    payload = json.dumps(
        batch,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    try:
        response = invoke_prompt(
            BATCH_CHUNK_RELEVANCE_PROMPT,
            llm,
            {
                "question": question,
                "chunks": payload,
            },
        )

        result = _parse_evaluation_response(response)

        return _validate_chunk_judgments(
            result,
            expected_ids,
        )

    except EVALUATION_ERRORS as exc:
        logger.exception(
            "Batched chunk relevance evaluation failed "
            "for batch starting at index %s.",
            start,
        )
        raise RuntimeError(
            "Chunk relevance evaluation was incomplete. "
            "Retrieval metrics cannot be calculated reliably."
        ) from exc


def calculate_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str] | None,
    k: int,
    candidate_set_complete: bool = False,
) -> dict:
    """Calculate Precision@K, Recall@K, MRR and NDCG@K.

    Recall@K is calculated only when the caller confirms that relevant_ids
    contains judgments for the complete candidate set. Incomplete candidate
    sets retain ``None`` for recall.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("K must be a positive integer.")

    if not isinstance(candidate_set_complete, bool):
        raise TypeError("Candidate-set completeness must be a boolean.")

    if not isinstance(retrieved_ids, list):
        raise TypeError("Retrieved IDs must be a list.")

    if any(
        not isinstance(item, str) or not item.strip()
        for item in retrieved_ids
    ):
        raise TypeError("Retrieved IDs must contain non-empty strings.")

    if relevant_ids is not None:
        if not isinstance(relevant_ids, list):
            raise TypeError("Relevant IDs must be a list or None.")

        if any(
            not isinstance(item, str) or not item.strip()
            for item in relevant_ids
        ):
            raise TypeError("Relevant IDs must contain non-empty strings.")

    if relevant_ids is None:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "mrr": None,
            "ndcg_at_k": None,
            "k": k,
            "relevant_count": None,
        }

    relevant_set = set(relevant_ids)
    top_k = list(dict.fromkeys(retrieved_ids))[:k]

    relevant_ranks = [
        rank
        for rank, document_id in enumerate(top_k, start=1)
        if document_id in relevant_set
    ]

    relevant_retrieved = len(relevant_ranks)
    precision = relevant_retrieved / k

    recall = None

    if candidate_set_complete:
        recall = (
            relevant_retrieved / len(relevant_set)
            if relevant_set
            else 0.0
        )

    mrr = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0.0
    )

    dcg = sum(
        1 / log2(rank + 1)
        for rank in relevant_ranks
    )

    ideal_relevant_count = min(len(relevant_set), k)

    ideal_dcg = sum(
        1 / log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4) if recall is not None else None,
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
        "k": k,
        "relevant_count": len(relevant_set),
    }


class RAGEvaluator:
    """Evaluate answer quality, context relevance and retrieval quality.

    Default configuration:
        API 4: Shared Chat and Dashboard answer-quality evaluation.
        API 5: Chunk-relevance evaluation worker 1.
        API 6: Chunk-relevance evaluation worker 2.

    Legacy/injected configuration:
        Explicitly supplied LLM clients remain supported.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        llm=None,
        evaluation_llm=None,
        answer_evaluation_llm=None,
        chunk_evaluation_llm=None,
        chunk_evaluation_llm_2=None,
        chunk_batch_size: int = _DEFAULT_CHUNK_BATCH_SIZE,
    ) -> None:
        """Initialize evaluation clients with backward compatibility."""
        if (
            not isinstance(chunk_batch_size, int)
            or isinstance(chunk_batch_size, bool)
            or chunk_batch_size <= 0
        ):
            raise ValueError(
                "Chunk batch size must be a positive integer."
            )

        self.chunk_batch_size = chunk_batch_size

        legacy_llm = (
            evaluation_llm
            if evaluation_llm is not None
            else llm
        )

        self._legacy_mode = legacy_llm is not None

        if self._legacy_mode:
            self.evaluation_llm = legacy_llm

            self.answer_evaluation_llm = (
                answer_evaluation_llm
                if answer_evaluation_llm is not None
                else legacy_llm
            )

            self.chunk_evaluation_llm = (
                chunk_evaluation_llm
                if chunk_evaluation_llm is not None
                else legacy_llm
            )

            self.chunk_evaluation_llm_2 = chunk_evaluation_llm_2

        else:
            # API 4 — Shared Chat and Dashboard answer evaluation.
            self.evaluation_llm = create_chat_groq("evaluation")

            self.answer_evaluation_llm = (
                answer_evaluation_llm
                if answer_evaluation_llm is not None
                else self.evaluation_llm
            )

            # API 5 — Chunk relevance evaluation worker 1.
            self.chunk_evaluation_llm = (
                chunk_evaluation_llm
                if chunk_evaluation_llm is not None
                else create_chat_groq("chunk_evaluation")
            )

            # API 6 — Chunk relevance evaluation worker 2.
            self.chunk_evaluation_llm_2 = (
                chunk_evaluation_llm_2
                if chunk_evaluation_llm_2 is not None
                else create_chat_groq("chunk_evaluation_2")
            )

    def evaluate_chunk_relevance(
        self,
        question: str,
        documents: list,
    ) -> dict:
        """Evaluate chunks using shared cache and parallel token-aware workers."""
        return _evaluate_chunks(
            question=question,
            documents=documents,
            llm=self.chunk_evaluation_llm,
            llm_2=self.chunk_evaluation_llm_2,
            batch_size=self.chunk_batch_size,
            evaluate_batch=_evaluate_chunk_batch,
        )

    def evaluate_answer(
        self,
        question: str,
        answer: str,
    ) -> dict:
        """Evaluate answer relevance using a numerical score."""
        _validate_text(question, "Question")
        _validate_text(answer, "Answer")

        return _evaluate_numeric_prompt(
            CHAT_ANSWER_RELEVANCE_EVALUATION_PROMPT,
            self.answer_evaluation_llm,
            {
                "question": question,
                "answer": answer,
            },
        )

    def evaluate_faithfulness(
        self,
        answer: str,
        context: str,
    ) -> dict:
        """Evaluate whether the answer is supported by retrieved context."""
        _validate_text(answer, "Answer")

        if not isinstance(context, str):
            raise ValueError("Context must be a string.")

        if not context.strip():
            return {
                "score": None,
                "reason": (
                    "Faithfulness cannot be evaluated without context."
                ),
            }

        return _evaluate_numeric_prompt(
            CHAT_FAITHFULNESS_EVALUATION_PROMPT,
            self.answer_evaluation_llm,
            {
                "context": context,
                "answer": answer,
            },
        )

    def evaluate_context(
        self,
        question: str,
        contexts: list[str],
    ) -> dict:
        """Evaluate the relevance of retrieved passages to the question."""
        _validate_text(question, "Question")

        if not isinstance(contexts, list):
            raise TypeError("Contexts must be a list.")

        if not contexts:
            return {
                "score": None,
                "relevant_count": 0,
                "total_count": 0,
                "details": [],
            }

        details = []

        for index, context in enumerate(contexts):
            _validate_text(context, f"Context at index {index}")

            try:
                result = _evaluate_numeric_prompt(
                    CHAT_CONTEXT_RELEVANCE_EVALUATION_PROMPT,
                    self.answer_evaluation_llm,
                    {
                        "question": question,
                        "context": context,
                    },
                )

                details.append({
                    "score": result["score"],
                    "reason": result["reason"],
                })

            except EVALUATION_ERRORS as exc:
                logger.exception(
                    "Context evaluation failed at index %s.",
                    index,
                )
                raise RuntimeError(
                    "Context evaluation was incomplete. "
                    "A reliable relevance score cannot be calculated."
                ) from exc

        scores = [
            item["score"]
            for item in details
        ]

        relevant_count = sum(
            1
            for score in scores
            if score > 0.5 + _SCORE_TOLERANCE
        )

        return {
            "score": _calculate_average(scores),
            "relevant_count": relevant_count,
            "total_count": len(contexts),
            "details": details,
            "reason": (
                "Average relevance score across retrieved passages."
            ),
        }

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str] | None = None,
    ) -> dict:
        """Evaluate answer quality using the configured answer LLM."""
        _validate_text(question, "Question")
        _validate_text(answer, "Answer")

        if contexts is None:
            contexts = []

        _validate_contexts(contexts)

        try:
            if self._legacy_mode:
                answer_result = self.evaluate_answer(
                    question,
                    answer,
                )

                faithfulness_result = (
                    self.evaluate_faithfulness(
                        answer,
                        "\n\n".join(contexts),
                    )
                    if contexts
                    else {
                        "score": None,
                        "reason": (
                            "Faithfulness cannot be evaluated without context."
                        ),
                    }
                )

                context_result = self.evaluate_context(
                    question,
                    contexts,
                )

            else:
                response = invoke_prompt(
                    COMBINED_ANSWER_EVALUATION_PROMPT,
                    self.answer_evaluation_llm,
                    {
                        "question": question,
                        "answer": answer,
                        "context": "\n\n".join(contexts),
                    },
                )

                result = _parse_evaluation_response(response)

                answer_result = _parse_metric_result(
                    result,
                    "answer_relevance",
                )

                if contexts:
                    faithfulness_result = _parse_metric_result(
                        result,
                        "faithfulness",
                    )

                    context_metric = _parse_metric_result(
                        result,
                        "context_relevance",
                    )

                    context_result = {
                        "score": context_metric["score"],
                        "reason": context_metric["reason"],
                        "relevant_count": None,
                        "total_count": len(contexts),
                        "details": [
                            {
                                "score": context_metric["score"],
                                "reason": context_metric["reason"],
                            }
                        ],
                        "evaluation_scope": "combined_context",
                    }

                else:
                    faithfulness_result = {
                        "score": None,
                        "reason": (
                            "Faithfulness cannot be evaluated without context."
                        ),
                    }

                    context_result = {
                        "score": None,
                        "relevant_count": 0,
                        "total_count": 0,
                        "details": [],
                    }

        except EVALUATION_ERRORS as exc:
            logger.exception("Answer evaluation failed.")
            raise RuntimeError("Answer evaluation failed.") from exc

        available_scores = [
            item["score"]
            for item in (
                answer_result,
                faithfulness_result,
                context_result,
            )
            if item["score"] is not None
        ]

        return {
            "question": question,
            "answer": answer,
            "answer_relevance": answer_result,
            "faithfulness": faithfulness_result,
            "context_relevance": context_result,
            "overall_score": _calculate_average(available_scores),
        }

    def evaluate_dataset(
        self,
        examples: list[dict],
    ) -> dict:
        """Evaluate a collection of examples and aggregate metrics."""
        if not isinstance(examples, list) or not examples:
            raise ValueError("Evaluation dataset must not be empty.")

        results = []

        for index, example in enumerate(examples):
            try:
                if not isinstance(example, dict):
                    raise TypeError(
                        "Each evaluation example must be a dictionary."
                    )

                result = self.evaluate(
                    question=example["question"],
                    answer=example["answer"],
                    contexts=example.get("contexts", []),
                )

                results.append(result)

            except EVALUATION_ERRORS:
                logger.exception(
                    "Evaluation failed for example %s.",
                    index,
                )

        if not results:
            raise RuntimeError(
                "No evaluation examples completed successfully."
            )

        answer_scores = [
            item["answer_relevance"]["score"]
            for item in results
            if item["answer_relevance"]["score"] is not None
        ]

        faithfulness_scores = [
            item["faithfulness"]["score"]
            for item in results
            if item["faithfulness"]["score"] is not None
        ]

        context_scores = [
            item["context_relevance"]["score"]
            for item in results
            if item["context_relevance"]["score"] is not None
        ]

        overall_scores = [
            item["overall_score"]
            for item in results
            if item["overall_score"] is not None
        ]

        return {
            "total_examples": len(examples),
            "evaluated_examples": len(results),
            "failed_examples": len(examples) - len(results),
            "average_answer_relevance": _calculate_average(
                answer_scores
            ),
            "average_faithfulness": _calculate_average(
                faithfulness_scores
            ),
            "average_context_relevance": _calculate_average(
                context_scores
            ),
            "average_overall_score": _calculate_average(
                overall_scores
            ),
            "results": results,
        }
