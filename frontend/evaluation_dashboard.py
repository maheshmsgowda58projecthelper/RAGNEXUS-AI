
"""Independent RAG retrieval comparison and evaluation dashboard."""

from datetime import datetime, timezone
import logging

import streamlit as st

from frontend.evaluation_dashboard_helpers import (
    _calculate_retrieval_results,
    _compare_retrieval,
    _extract_score_and_reason,
    _format_latency,
    _format_score,
    _get_retrieval_judgments,
    _run_answer_evaluation,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Corpus snapshot
# ---------------------------------------------------------------------


def _get_corpus_snapshot(corpus_coordinator, session_id: str):
    """Get and validate the active corpus snapshot."""
    if corpus_coordinator is None:
        raise ValueError(
            "CorpusCoordinator is required for generation-pinned "
            "evaluation."
        )

    snapshot = corpus_coordinator.snapshot(session_id)

    generation_id = getattr(snapshot, "generation_id", None)
    corpus_version = getattr(snapshot, "corpus_version", None)

    if not isinstance(generation_id, str) or not generation_id.strip():
        raise ValueError(
            "The active corpus snapshot does not contain a valid "
            "generation ID."
        )

    if corpus_version is None:
        raise ValueError(
            "The active corpus snapshot does not contain a corpus version."
        )

    return snapshot


# ---------------------------------------------------------------------
# Chat query integration
# ---------------------------------------------------------------------


def _get_chat_queries(session_id: str) -> dict:
    """Return successful assistant answers available for evaluation."""
    messages_key = f"chat_messages_{session_id}"
    messages = st.session_state.get(messages_key, [])
    chat_queries = {}

    for message in messages:
        if message.get("role") != "assistant":
            continue

        query_id = message.get("query_id")
        question = message.get("question")
        answer = message.get("answer") or message.get("content")

        if not all((
            isinstance(query_id, str),
            query_id.strip(),
            isinstance(question, str),
            question.strip(),
            isinstance(answer, str),
            answer.strip(),
        )):
            continue

        chat_queries[query_id] = {
            "query_id": query_id,
            "question": question.strip(),
            "answer": answer.strip(),
        }

    return chat_queries


def _render_input_section(session_id: str) -> tuple:
    """Render manual inputs or select an existing chat query."""
    st.subheader("1. Input Your Evaluation Data")

    question_key = f"manual_evaluation_question_{session_id}"
    answer_key = f"manual_evaluation_answer_{session_id}"
    expected_key = f"manual_evaluation_expected_{session_id}"

    chat_queries = _get_chat_queries(session_id)
    query_options = ["Manual evaluation", *chat_queries.keys()]

    selected_query_id = st.selectbox(
        "Evaluation source",
        options=query_options,
        format_func=lambda value: (
            "Manual evaluation"
            if value == "Manual evaluation"
            else (
                chat_queries[value]["question"][:100]
                + (
                    "..."
                    if len(chat_queries[value]["question"]) > 100
                    else ""
                )
            )
        ),
        key=f"evaluation_source_{session_id}",
    )

    query_id = None

    if selected_query_id != "Manual evaluation":
        selected_query = chat_queries[selected_query_id]
        query_id = selected_query["query_id"]

        st.caption(
            "Using the original question and generated answer "
            "from your selected chat conversation."
        )

        question = selected_query["question"]
        generated_answer = selected_query["answer"]

        st.text_area(
            "Selected Chat Question",
            value=question,
            height=100,
            disabled=True,
            key=f"selected_chat_question_{session_id}",
        )

        st.text_area(
            "Selected Chat Answer",
            value=generated_answer,
            height=150,
            disabled=True,
            key=f"selected_chat_answer_{session_id}",
        )

    else:
        column1, column2 = st.columns(2)

        with column1:
            st.text_area(
                "Question *",
                key=question_key,
                height=130,
                placeholder="Enter your evaluation question...",
            )

        with column2:
            st.text_area(
                "Generated Answer *",
                key=answer_key,
                height=130,
                placeholder="Enter the generated answer...",
            )

        question = st.session_state.get(question_key, "").strip()
        generated_answer = st.session_state.get(
            answer_key,
            "",
        ).strip()

    st.text_area(
        "Expected / Actual Answer *",
        key=expected_key,
        height=130,
        placeholder="Enter the expected or reference answer...",
    )

    expected_answer = st.session_state.get(
        expected_key,
        "",
    ).strip()

    return (
        question,
        generated_answer,
        expected_answer,
        query_id,
    )


# ---------------------------------------------------------------------
# UI: Retrieval comparison
# ---------------------------------------------------------------------


def _render_documents(documents: list) -> None:
    """Display retrieved documents."""
    if not documents:
        st.info("No documents were retrieved.")
        return

    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}

        st.markdown(
            f"**Chunk {index} — "
            f"{metadata.get('filename', 'Unknown file')}**"
        )

        st.write(document.page_content)

        st.caption(
            f"Page: {metadata.get('page', 'Unavailable')}"
        )

        if index < len(documents):
            st.divider()


def _render_retrieval_comparison(comparison: dict) -> None:
    """Display Vector and Hybrid retrieval comparison."""
    st.subheader("2. Retrieval Comparison")

    vector_result = comparison["vector"]
    hybrid_result = comparison["hybrid"]

    vector_column, hybrid_column = st.columns(2)

    with vector_column:
        with st.container(border=True):
            st.markdown("### Vector Retrieval")
            st.metric(
                "Retrieved chunks",
                vector_result["document_count"],
            )
            st.metric(
                "Latency",
                _format_latency(vector_result["latency"]),
            )

    with hybrid_column:
        with st.container(border=True):
            st.markdown("### Hybrid Retrieval")
            st.metric(
                "Retrieved chunks",
                hybrid_result["document_count"],
            )
            st.metric(
                "Latency",
                _format_latency(hybrid_result["latency"]),
            )

    st.caption(f"Top-K: {comparison['top_k']}")
    st.caption(
        f"Corpus generation: {comparison['generation_id']}"
    )

    with st.expander("View retrieved documents"):
        vector_tab, hybrid_tab = st.tabs(
            [
                "Vector Results",
                "Hybrid Results",
            ]
        )

        with vector_tab:
            _render_documents(vector_result["documents"])

        with hybrid_tab:
            _render_documents(hybrid_result["documents"])


# ---------------------------------------------------------------------
# UI: Retrieval evaluation
# ---------------------------------------------------------------------


def _render_retrieval_evaluation(results: dict) -> None:
    """Display Vector and Hybrid retrieval quality metrics."""
    st.subheader("3. Retrieval Evaluation")

    metrics = [
        ("Precision", "precision_at_k"),
        ("Recall", "recall_at_k"),
        ("MRR", "mrr"),
        ("NDCG", "ndcg_at_k"),
    ]

    top_k = results["top_k"]
    rows = []

    for label, key in metrics:
        rows.append({
            "Metric": (
                f"{label}@{top_k}"
                if label in ("Precision", "Recall", "NDCG")
                else label
            ),
            "Vector": _format_score(
                results["Vector Search"].get(key)
            ),
            "Hybrid": _format_score(
                results["Hybrid Search"].get(key)
            ),
        })

    rows.append({
        "Metric": "Top-K",
        "Vector": str(top_k),
        "Hybrid": str(top_k),
    })

    st.table(rows)

    st.caption(
        f"LLM judged {results['judged_relevant_count']} relevant "
        f"chunks out of {results['judged_total_chunks']} total chunks. "
        "These relevance labels are estimates, not human-verified "
        "ground truth."
    )


# ---------------------------------------------------------------------
# UI: Answer quality
# ---------------------------------------------------------------------


def _render_answer_quality(results: dict) -> None:
    """Display answer-quality metrics with their reasons."""
    st.subheader("4. Answer Quality Evaluation")

    st.caption(
        "Evaluation results include the score and explanation "
        "for each metric."
    )

    labels = [
        "Answer Relevance",
        "Faithfulness",
        "Context Relevance",
    ]

    columns = st.columns(3)

    for column, label in zip(columns, labels):
        result = results.get(label)

        with column:
            with st.container(border=True):
                st.markdown(f"**{label}**")

                if result is None:
                    st.metric("Score", "Not evaluated")
                    continue

                score, reason = _extract_score_and_reason(result)

                st.metric(
                    "Score",
                    _format_score(score),
                )

                if reason:
                    st.caption(f"Reason: {reason}")


# ---------------------------------------------------------------------
# Main evaluation workflow
# ---------------------------------------------------------------------



def _run_complete_evaluation(
    evaluator,
    stores: dict,
    evaluation_data: dict,
) -> dict:
    """Run evaluation against one pinned corpus snapshot."""
    if evaluator is None:
        raise ValueError(
            "The RAG evaluator has not been configured."
        )

    question = evaluation_data["question"]
    session_id = stores["session_id"]

    snapshot = _get_corpus_snapshot(
        stores["corpus_coordinator"],
        session_id,
    )

    generation_id = snapshot.generation_id
    corpus_version = str(snapshot.corpus_version)

    with st.spinner("Comparing Vector and Hybrid retrieval..."):
        comparison = _compare_retrieval(
            vector_store=stores["vector_store"],
            keyword_store=stores["keyword_store"],
            session_id=session_id,
            question=question,
            generation_id=generation_id,
        )

    with st.spinner(
        "Evaluating relevance across the indexed document corpus..."
    ):
        judgments = _get_retrieval_judgments(
            evaluator=evaluator,
            stores={
                "vector_store": stores["vector_store"],
                "session_id": session_id,
            },
            comparison=comparison,
            generation_id=generation_id,
            corpus_version=corpus_version,
        )

        retrieval_results = _calculate_retrieval_results(
            comparison=comparison,
            cached=judgments,
        )

    contexts = [
        document.page_content
        for document in comparison["hybrid"]["documents"]
    ]

    with st.spinner("Evaluating answer quality..."):
        answer_results = _run_answer_evaluation(
            evaluator=evaluator,
            question=question,
            answer=evaluation_data["generated_answer"],
            reference_answer=evaluation_data["expected_answer"],
            contexts=contexts,
        )

    return {
        "comparison": comparison,
        "retrieval_results": retrieval_results,
        "answer_results": answer_results,
        "question": question,
        "generated_answer": evaluation_data["generated_answer"],
        "expected_answer": evaluation_data["expected_answer"],
        "query_id": evaluation_data.get("query_id"),
        "corpus_generation": generation_id,
        "corpus_version": corpus_version,
    }


def _render_evaluation_results(results: dict) -> None:
    """Render all evaluation results."""
    st.divider()
    _render_retrieval_comparison(results["comparison"])

    st.divider()
    _render_retrieval_evaluation(results["retrieval_results"])

    st.divider()
    _render_answer_quality(results["answer_results"])


# ---------------------------------------------------------------------
# Evaluation history
# ---------------------------------------------------------------------


def _evaluation_history_key(session_id: str) -> str:
    """Return the session-specific evaluation history key."""
    return f"evaluation_history_{session_id}"


def _save_evaluation_history(
    session_id: str,
    results: dict,
) -> None:
    """Append one completed evaluation to session history."""
    history_key = _evaluation_history_key(session_id)

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    history_record = {
        **results,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }

    st.session_state[history_key].append(history_record)


def _render_evaluation_history(session_id: str) -> None:
    """Render each evaluation history entry as an independent expander."""
    st.subheader("5. Evaluation History")

    history = st.session_state.get(
        _evaluation_history_key(session_id),
        [],
    )

    if not history:
        st.info("No evaluations submitted yet.")
        return

    recent_evaluations = list(reversed(history[-5:]))

    for index, evaluation in enumerate(recent_evaluations, start=1):
        submitted_at = evaluation.get("submitted_at")

        if submitted_at:
            try:
                timestamp = datetime.fromisoformat(
                    submitted_at
                ).astimezone().strftime("%Y-%m-%d %I:%M %p")
            except (TypeError, ValueError):
                timestamp = "Unknown time"
        else:
            timestamp = "Unknown time"

        question = evaluation.get("question", "Untitled evaluation")

        with st.expander(
            f"Evaluation {len(history) - index + 1} — "
            f"{question} · {timestamp}",
            expanded=False,
        ):
            st.markdown("**Question**")
            st.write(question)

            st.markdown("**Generated Answer**")
            st.write(evaluation.get("generated_answer", "—"))

            st.markdown("**Expected Answer**")
            st.write(evaluation.get("expected_answer", "—"))

            st.caption(
                "Corpus generation: "
                f"{evaluation.get('corpus_generation', 'Unknown')}"
            )

            _render_evaluation_results(evaluation)


# ---------------------------------------------------------------------
# Evaluation submission
# ---------------------------------------------------------------------


def _process_evaluation_submission(
    evaluator,
    stores: dict,
    evaluation_data: dict,
    result_key: str,
) -> bool:
    """Run evaluation and store results independently of Monitoring."""
    try:
        results = _run_complete_evaluation(
            evaluator=evaluator,
            stores=stores,
            evaluation_data=evaluation_data,
        )

        st.session_state[result_key] = results

        _save_evaluation_history(
            session_id=stores["session_id"],
            results=results,
        )

        st.success("Comparison and evaluation completed.")
        return True

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Complete RAG evaluation failed.")

        st.error(
            "Evaluation could not be completed. "
            "Check the evaluator, active corpus generation "
            "and retrieval stores."
        )

        return False


def _evaluation_inputs_match(
    results: dict,
    evaluation_data: dict,
    generation_id: str,
) -> bool:
    """Check evaluation inputs and corpus generation against saved results."""
    return (
        results.get("question"),
        results.get("generated_answer"),
        results.get("expected_answer"),
        results.get("query_id"),
        results.get("corpus_generation"),
    ) == (
        evaluation_data["question"],
        evaluation_data["generated_answer"],
        evaluation_data["expected_answer"],
        evaluation_data.get("query_id"),
        generation_id,
    )


def _get_missing_evaluation_inputs(
    question: str,
    generated_answer: str,
    expected_answer: str,
) -> list[str]:
    """Return the required evaluation fields that are empty."""
    required_inputs = {
        "Question": question,
        "Generated Answer": generated_answer,
        "Expected / Actual Answer": expected_answer,
    }

    return [
        label
        for label, value in required_inputs.items()
        if not isinstance(value, str) or not value.strip()
    ]


# ---------------------------------------------------------------------
# Dashboard submission helpers
# ---------------------------------------------------------------------


def _handle_dashboard_submission(
    evaluator,
    stores: dict,
    input_values: tuple,
    result_key: str,
) -> None:
    """Validate inputs and process a dashboard evaluation submission."""
    question, generated_answer, expected_answer, query_id = input_values

    missing_inputs = _get_missing_evaluation_inputs(
        question,
        generated_answer,
        expected_answer,
    )

    if missing_inputs:
        st.warning(
            "Please provide all required inputs before evaluation: "
            + ", ".join(missing_inputs)
            + "."
        )
        return

    st.session_state.pop(result_key, None)

    evaluation_data = {
        "question": question.strip(),
        "generated_answer": generated_answer.strip(),
        "expected_answer": expected_answer.strip(),
        "query_id": query_id,
    }

    _process_evaluation_submission(
        evaluator=evaluator,
        stores=stores,
        evaluation_data=evaluation_data,
        result_key=result_key,
    )


def _render_current_evaluation(
    results: dict,
    input_values: tuple,
    generation_id: str,
) -> None:
    """Render saved results only when inputs and generation still match."""
    question, generated_answer, expected_answer, query_id = input_values

    evaluation_data = {
        "question": question.strip(),
        "generated_answer": generated_answer.strip(),
        "expected_answer": expected_answer.strip(),
        "query_id": query_id,
    }

    if _evaluation_inputs_match(
        results,
        evaluation_data,
        generation_id,
    ):
        _render_evaluation_results(results)
    else:
        st.info(
            "Your inputs or active corpus generation have changed. "
            "Click Compare and Evaluate again to generate updated results."
        )


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------


def render_evaluation_dashboard(
    evaluator,
    vector_store,
    keyword_store,
    session_id: str,
    corpus_coordinator,
) -> None:
    """Render the independent RAG evaluation dashboard."""
    st.title("Evaluation Dashboard")

    st.caption(
        "Compare retrieval quality and evaluate answer accuracy. "
        "You can evaluate an existing chat answer or enter data manually."
    )

    if not session_id:
        st.error("An active session is required.")
        return

    try:
        active_snapshot = _get_corpus_snapshot(
            corpus_coordinator,
            session_id,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception("Unable to read the active corpus snapshot.")
        st.error(f"Unable to access the active corpus: {exc}")
        return

    input_values = _render_input_section(session_id)

    st.divider()

    result_key = f"manual_evaluation_results_{session_id}"

    stores = {
        "vector_store": vector_store,
        "keyword_store": keyword_store,
        "session_id": session_id,
        "corpus_coordinator": corpus_coordinator,
    }

    if st.button(
        "Compare and Evaluate",
        type="primary",
        width="stretch",
        key=f"compare_and_evaluate_{session_id}",
    ):
        _handle_dashboard_submission(
            evaluator=evaluator,
            stores=stores,
            input_values=input_values,
            result_key=result_key,
        )

    results = st.session_state.get(result_key)

    if results:
        _render_current_evaluation(
            results=results,
            input_values=input_values,
            generation_id=active_snapshot.generation_id,
        )

    _render_evaluation_history(session_id)
