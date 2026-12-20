
"""Answer-quality evaluation calculations and monitoring UI."""

import streamlit as st


# ---------------------------------------------------------------------
# Answer-quality calculations
# ---------------------------------------------------------------------


def get_valid_quality_score(metric) -> float | None:
    """Return a valid normalized quality score."""
    if not isinstance(metric, dict):
        return None

    score = metric.get("score")

    if isinstance(score, bool):
        return None

    if not isinstance(score, (int, float)):
        return None

    if not 0.0 <= float(score) <= 1.0:
        return None

    return float(score)


def calculate_answer_quality_averages(queries: list) -> dict:
    """Calculate averages from available completed answer evaluations."""
    metric_keys = (
        "answer_relevance",
        "faithfulness",
        "context_relevance",
    )

    scores = {key: [] for key in metric_keys}

    for query in queries:
        evaluation = query.get("answer_quality_evaluation")

        if not isinstance(evaluation, dict):
            continue

        for key in metric_keys:
            score = get_valid_quality_score(
                evaluation.get(key)
            )

            if score is not None:
                scores[key].append(score)

    return {
        key: {
            "average": (
                sum(values) / len(values)
                if values
                else None
            ),
            "count": len(values),
        }
        for key, values in scores.items()
    }


# ---------------------------------------------------------------------
# Answer-quality formatting
# ---------------------------------------------------------------------


def format_quality_score(metric) -> str:
    """Format an answer-quality score on a 0–1 scale."""
    score = get_valid_quality_score(metric)

    if score is None:
        return "Unavailable"

    return f"{score:.2f}"


def format_overall_quality(evaluation: dict) -> str:
    """Format the overall answer-quality score."""
    score = evaluation.get("overall_score")

    if isinstance(score, bool):
        return "Unavailable"

    if not isinstance(score, (int, float)):
        return "Unavailable"

    if not 0.0 <= float(score) <= 1.0:
        return "Unavailable"

    return f"{float(score):.2f}"


# ---------------------------------------------------------------------
# UI: Session-average answer quality
# ---------------------------------------------------------------------


def render_answer_quality_averages(queries: list) -> None:
    """Display session-average answer-quality evaluation scores."""
    st.markdown("**Answer Quality — Session Average**")

    averages = calculate_answer_quality_averages(queries)

    metric_labels = (
        ("Answer Relevance", "answer_relevance"),
        ("Faithfulness", "faithfulness"),
        ("Context Relevance", "context_relevance"),
    )

    rows = []

    for label, key in metric_labels:
        result = averages[key]
        average = result["average"]

        rows.append({
            "Metric": label,
            "Average Score": (
                f"{average:.2f}"
                if average is not None
                else "Not evaluated"
            ),
            "Evaluations": result["count"],
        })

    st.table(rows)

    completed_count = sum(
        1
        for query in queries
        if isinstance(
            query.get("answer_quality_evaluation"),
            dict,
        )
        and query["answer_quality_evaluation"]
    )

    st.caption(
        "Averages use available valid scores from completed Chat "
        f"evaluations. Completed evaluation records: {completed_count}."
    )


# ---------------------------------------------------------------------
# UI: Per-query answer-quality evaluation
# ---------------------------------------------------------------------


def _render_context_quality_details(metric: dict) -> None:
    """Display individual context relevance explanations."""
    details = metric.get("details", [])

    if not details:
        st.caption("No context-level explanations were returned.")
        return

    for index, detail in enumerate(details, start=1):
        if not isinstance(detail, dict):
            continue

        score = format_quality_score(detail)
        reason = detail.get(
            "reason",
            "No explanation returned.",
        )

        st.write(f"Context {index} — {score}: {reason}")


def _render_quality_metric_details(
    label: str,
    metric: dict,
) -> None:
    """Display one answer-quality metric and its explanation."""
    st.markdown(f"**{label}**")
    st.metric(
        label,
        format_quality_score(metric),
    )

    reason = metric.get("reason")

    if reason:
        st.caption(f"Reason: {reason}")
    elif label != "Context Relevance":
        st.caption("No explanation was returned.")

    if label == "Context Relevance":
        _render_context_quality_details(metric)


def render_answer_quality_evaluation(query: dict) -> None:
    """Display automatic answer-quality evaluation for one query."""
    st.markdown("**Answer Quality Evaluation**")

    evaluation = query.get("answer_quality_evaluation")

    if not isinstance(evaluation, dict) or not evaluation:
        st.info(
            "Automatic answer-quality evaluation is unavailable "
            "for this query."
        )
        return

    metric_names = (
        ("Answer Relevance", "answer_relevance"),
        ("Faithfulness", "faithfulness"),
        ("Context Relevance", "context_relevance"),
    )

    columns = st.columns(4)

    for column, (label, key) in zip(columns[:3], metric_names):
        column.metric(
            label,
            format_quality_score(evaluation.get(key)),
        )

    columns[3].metric(
        "Overall Quality",
        format_overall_quality(evaluation),
    )

    st.divider()

    for label, key in metric_names:
        metric = evaluation.get(key)

        if not isinstance(metric, dict):
            st.markdown(f"**{label}**")
            st.caption("Evaluation details are unavailable.")
            continue

        _render_quality_metric_details(label, metric)
