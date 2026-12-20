
"""Session-isolated application monitoring and metrics."""

# pylint: disable=duplicate-code

from datetime import datetime, timezone
import logging

import streamlit as st

from frontend.monitoring_evaluation import (
    render_answer_quality_averages,
    render_answer_quality_evaluation,
)

logger = logging.getLogger(__name__)

RETRIEVAL_METRICS = {
    "precision": "Precision",
    "recall": "Recall",
    "mrr": "MRR",
    "ndcg": "NDCG",
}

RETRIEVAL_ALIASES = {
    "precision": ("precision", "precision_at_k"),
    "recall": ("recall", "recall_at_k"),
    "mrr": ("mrr",),
    "ndcg": ("ndcg", "ndcg_at_k"),
}


# ---------------------------------------------------------------------
# Monitoring state
# ---------------------------------------------------------------------


def _metrics_key(session_id: str) -> str:
    """Return a monitoring state key belonging to one session."""
    return f"monitoring_metrics_{session_id}"


def _get_metrics(session_id: str) -> dict:
    """Get or initialize monitoring data for a session."""
    key = _metrics_key(session_id)

    if key not in st.session_state:
        st.session_state[key] = {
            "queries": [],
            "ingestions": [],
        }

    return st.session_state[key]


def _record_metric(
    session_id: str,
    metric_type: str,
    data: dict,
) -> None:
    """Record a metric event for the active session."""
    if not session_id:
        return

    try:
        metrics = _get_metrics(session_id)
        metrics[metric_type].append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **data,
        })
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Could not record %s metrics.",
            metric_type,
        )


# ---------------------------------------------------------------------
# Retrieval evaluation normalization
# ---------------------------------------------------------------------


def _extract_score(value) -> float | None:
    """Extract a valid normalized score from a metric value."""
    if isinstance(value, dict):
        value = value.get("score")

    if isinstance(value, bool):
        return None

    try:
        score = float(value)
    except (TypeError, ValueError):
        return None

    if not 0.0 <= score <= 1.0:
        return None

    return score


def _normalize_retrieval_evaluation(evaluation) -> dict | None:
    """Normalize retrieval evaluation scores for one Chat query."""
    if not isinstance(evaluation, dict):
        return None

    normalized = {}

    for metric, aliases in RETRIEVAL_ALIASES.items():
        score = None

        for alias in aliases:
            if alias in evaluation:
                score = _extract_score(evaluation[alias])

                if score is not None:
                    break

        normalized[metric] = score

    # Support both names used by retrieval evaluation results.
    top_k = evaluation.get(
        "top_k",
        evaluation.get("k"),
    )

    try:
        normalized["top_k"] = (
            max(1, int(top_k))
            if top_k is not None
            else None
        )
    except (TypeError, ValueError):
        normalized["top_k"] = None

    if not any(
        normalized[metric] is not None
        for metric in RETRIEVAL_METRICS
    ):
        return None

    return normalized


def _get_retrieval_score(
    evaluation: dict | None,
    metric: str,
) -> float | None:
    """Get one normalized retrieval score."""
    if not isinstance(evaluation, dict):
        return None

    return _extract_score(evaluation.get(metric))


# ---------------------------------------------------------------------
# Query and ingestion recording
# ---------------------------------------------------------------------


def record_query(
    session_id: str,
    latency_seconds: float,
    cache_hit: bool,
    source_count: int,
    retrieval_data: dict | None = None,
) -> None:
    """Record automatic Chat query, retrieval, and quality metrics."""
    retrieval_data = retrieval_data or {}

    retrieved_count = retrieval_data.get(
        "retrieved_count",
        source_count,
    )
    top_k = retrieval_data.get("top_k")

    retrieval_evaluation = _normalize_retrieval_evaluation(
        retrieval_data.get("retrieval_evaluation")
    )

    _record_metric(
        session_id,
        "queries",
        {
            "query_id": (
                str(retrieval_data.get("query_id", "")).strip()
                or None
            ),
            "question": str(
                retrieval_data.get("question", "")
            ).strip(),
            "answer": str(
                retrieval_data.get("answer", "")
            ).strip(),
            "latency_seconds": max(0.0, float(latency_seconds)),
            "cache_hit": bool(cache_hit),
            "cache_status": str(
                retrieval_data.get(
                    "cache_status",
                    "HIT" if cache_hit else "MISS",
                )
            ).upper(),
            "source_count": max(0, int(source_count)),
            "retrieved_count": max(0, int(retrieved_count)),
            "top_k": (
                max(1, int(top_k))
                if top_k is not None
                else None
            ),
            "entity_count": max(
                0,
                int(retrieval_data.get("entity_count", 0)),
            ),
            "relationship_count": max(
                0,
                int(retrieval_data.get("relationship_count", 0)),
            ),
            "graph_extraction_error": bool(
                retrieval_data.get(
                    "graph_extraction_error",
                    False,
                )
            ),
            "answer_quality_evaluation": retrieval_data.get(
                "answer_quality_evaluation"
            ),
            "retrieval_evaluation": retrieval_evaluation,
        },
    )


def record_ingestion(
    session_id: str,
    filename: str,
    chunks: int,
    entities: int,
    relationships: int,
) -> None:
    """Record document ingestion metrics for the active session."""
    _record_metric(
        session_id,
        "ingestions",
        {
            "filename": filename,
            "chunks": max(0, int(chunks)),
            "entities": max(0, int(entities)),
            "relationships": max(0, int(relationships)),
        },
    )


# ---------------------------------------------------------------------
# Monitoring calculations
# ---------------------------------------------------------------------


def _calculate_query_metrics(queries: list) -> dict:
    """Calculate query performance statistics."""
    query_count = len(queries)

    cache_hits = sum(
        1
        for item in queries
        if str(
            item.get(
                "cache_status",
                "HIT" if item.get("cache_hit", False) else "MISS",
            )
        ).upper() == "HIT"
    )

    return {
        "query_count": query_count,
        "average_latency": (
            sum(
                item.get("latency_seconds", 0.0)
                for item in queries
            ) / query_count
            if query_count
            else 0.0
        ),
        "cache_hits": cache_hits,
        "cache_hit_rate": (
            cache_hits / query_count * 100
            if query_count
            else 0.0
        ),
    }


def _calculate_ingestion_metrics(ingestions: list) -> dict:
    """Calculate document ingestion statistics."""
    return {
        "document_count": len(ingestions),
        "total_chunks": sum(
            item["chunks"] for item in ingestions
        ),
    }


def _calculate_retrieval_quality_averages(
    queries: list,
) -> dict:
    """Calculate averages from available Chat retrieval evaluations."""
    results = {}

    for metric in RETRIEVAL_METRICS:
        scores = []

        for query in queries:
            evaluation = query.get("retrieval_evaluation")
            score = _get_retrieval_score(evaluation, metric)

            if score is not None:
                scores.append(score)

        results[metric] = {
            "average": (
                sum(scores) / len(scores)
                if scores
                else None
            ),
            "count": len(scores),
        }

    return results


# ---------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------


def _format_session_timestamp(value) -> str:
    """Format a session timestamp for display."""
    if not value:
        return "Unavailable"

    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return "Unavailable"

    if not isinstance(value, datetime):
        return "Unavailable"

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone().strftime("%Y-%m-%d %I:%M:%S %p")


def _format_latency(value) -> str:
    """Format query latency safely."""
    try:
        return f"{max(0.0, float(value)):.3f} s"
    except (TypeError, ValueError):
        return "Unavailable"


def _format_quality_score(value) -> str:
    """Format a normalized quality score."""
    if value is None:
        return "Not evaluated"

    return f"{value:.2f}"


# ---------------------------------------------------------------------
# UI: Session overview
# ---------------------------------------------------------------------


def _render_session_details(
    session_id: str,
    session_manager,
    query_count: int,
) -> None:
    """Display session identity and lifecycle information."""
    st.subheader("1. Session Overview")

    st.markdown("**Session ID**")
    st.code(session_id, language=None)

    session = None

    if session_manager is not None:
        try:
            session = session_manager.get_session(session_id)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Could not retrieve session monitoring data.")
            st.warning("Session details could not be retrieved.")

    if session_manager is not None and session is None:
        st.warning("The session registry record was not found.")

    columns = st.columns(4)

    columns[0].metric(
        "Session Status",
        "Active" if session is not None else "Unavailable",
    )
    columns[1].metric(
        "Total Queries",
        query_count,
    )
    columns[2].metric(
        "Created",
        _format_session_timestamp(
            getattr(session, "created_at", None)
        ),
    )
    columns[3].metric(
        "Last Activity",
        _format_session_timestamp(
            getattr(session, "last_activity", None)
        ),
    )


# ---------------------------------------------------------------------
# UI: Ingestion metrics
# ---------------------------------------------------------------------


def _render_ingestion_metrics(metrics: dict) -> None:
    """Display document ingestion summary metrics."""
    columns = st.columns(2)

    columns[0].metric(
        "Documents ingested",
        metrics["document_count"],
    )
    columns[1].metric(
        "Total chunks",
        metrics["total_chunks"],
    )


def _render_ingestion_section(ingestions: list) -> None:
    """Render document ingestion metrics."""
    st.subheader("2. Document Ingestion")

    metrics = _calculate_ingestion_metrics(ingestions)
    _render_ingestion_metrics(metrics)


def _render_ingested_documents(ingestions: list) -> None:
    """Display ingested documents and their indexing information."""
    st.subheader("3. Ingested Documents")

    if not ingestions:
        st.info(
            "No documents have been ingested in this session yet."
        )
        return

    for item in reversed(ingestions):
        with st.container(border=True):
            columns = st.columns([3, 1])

            columns[0].markdown(
                f"**{item.get('filename', 'Unknown document')}**"
            )
            columns[0].caption(
                f"{item['chunks']} chunks indexed · 1 document"
            )

            columns[1].metric(
                "Chunks",
                item["chunks"],
            )

            st.caption(
                f"Ingested: "
                f"{_format_session_timestamp(item.get('timestamp'))}"
            )


# ---------------------------------------------------------------------
# UI: Query performance
# ---------------------------------------------------------------------


def _render_query_metrics(metrics: dict) -> None:
    """Display query performance metrics."""
    columns = st.columns(4)

    columns[0].metric(
        "Total queries",
        metrics["query_count"],
    )
    columns[1].metric(
        "Average latency",
        f"{metrics['average_latency']:.3f} s",
    )
    columns[2].metric(
        "Cache hits",
        metrics["cache_hits"],
    )
    columns[3].metric(
        "Cache hit rate",
        f"{metrics['cache_hit_rate']:.1f}%",
    )


def _render_retrieval_quality_averages(queries: list) -> None:
    """Display session-level retrieval quality averages."""
    st.markdown("**Retrieval Quality — Session Average**")

    averages = _calculate_retrieval_quality_averages(queries)

    rows = []

    for metric, label in RETRIEVAL_METRICS.items():
        result = averages[metric]

        rows.append({
            "Metric": f"{label}@K" if metric in (
                "precision",
                "recall",
                "ndcg",
            ) else label,
            "Average Score": _format_quality_score(
                result["average"]
            ),
            "Evaluations": result["count"],
        })

    st.table(rows)

    evaluated_queries = max(
        (
            result["count"]
            for result in averages.values()
        ),
        default=0,
    )

    st.caption(
        "Averages use available valid Chat retrieval evaluations. "
        f"Evaluated query scores: {evaluated_queries}."
    )


def _render_query_performance(queries: list) -> None:
    """Render performance and both evaluation metric groups."""
    st.subheader("4. Query Performance")

    metrics = _calculate_query_metrics(queries)

    st.markdown("**Existing performance metrics**")
    _render_query_metrics(metrics)

    st.divider()

    answer_column, retrieval_column = st.columns(2)

    with answer_column:
        render_answer_quality_averages(queries)

    with retrieval_column:
        _render_retrieval_quality_averages(queries)


# ---------------------------------------------------------------------
# UI: Per-query retrieval details
# ---------------------------------------------------------------------


def _render_retrieval_metrics(query: dict) -> None:
    """Display retrieved chunk count and configured Top-K."""
    retrieved_count = query.get(
        "retrieved_count",
        query.get("source_count", 0),
    )
    top_k = query.get("top_k")

    columns = st.columns(2)

    columns[0].metric(
        "Retrieved chunks",
        retrieved_count,
    )
    columns[1].metric(
        "Top-K",
        top_k if top_k is not None else "Unavailable",
    )


def _render_query_retrieval_quality(query: dict) -> None:
    """Display retrieval evaluation metrics for one Chat query."""
    st.markdown("**B. Retrieval Quality**")

    evaluation = query.get("retrieval_evaluation")
    top_k = query.get("top_k")

    if isinstance(evaluation, dict):
        top_k = evaluation.get("top_k") or top_k

    if top_k is not None:
        st.caption(
            f"Retrieved chunks: {query.get('retrieved_count', 0)} "
            f"· Top-K: {top_k}"
        )

    columns = st.columns(4)

    for column, (metric, label) in zip(
        columns,
        RETRIEVAL_METRICS.items(),
    ):
        score = _get_retrieval_score(evaluation, metric)

        if metric in ("precision", "recall", "ndcg") and top_k:
            label = f"{label}@{top_k}"

        column.metric(
            label,
            _format_quality_score(score),
        )

    if not isinstance(evaluation, dict):
        st.caption(
            "Retrieval evaluation data is not available for this query."
        )


def _render_query_evaluation_sections(query: dict) -> None:
    """Display answer and retrieval quality in separate panels."""
    answer_column, retrieval_column = st.columns(2)

    with answer_column:
        st.markdown("**A. Answer Quality**")
        render_answer_quality_evaluation(query)

    with retrieval_column:
        _render_query_retrieval_quality(query)


# ---------------------------------------------------------------------
# UI: Recent query activity
# ---------------------------------------------------------------------


def _get_query_expander_title(
    query: dict,
    display_index: int,
) -> str:
    """Build a compact title for an expandable query."""
    question = (
        str(query.get("question") or "Question unavailable")
        .strip()
        .replace("\n", " ")
    )

    cache_status = str(
        query.get(
            "cache_status",
            "HIT" if query.get("cache_hit", False) else "MISS",
        )
    ).upper()

    latency_label = _format_latency(
        query.get("latency_seconds")
    )

    return (
        f"{display_index}. {question} "
        f"· {cache_status} "
        f"· {latency_label} "
        "· Completed"
    )


def _render_recent_query(query: dict) -> None:
    """Display one query and its individual metric information."""
    question = (
        query.get("question")
        or "Question unavailable"
    )

    st.markdown("**Question**")
    st.write(question)

    st.divider()

    columns = st.columns(4)

    cache_status = query.get(
        "cache_status",
        "HIT" if query.get("cache_hit", False) else "MISS",
    )

    columns[0].metric(
        "Cache status",
        cache_status,
    )
    columns[1].metric(
        "Graph entities",
        query.get("entity_count", 0),
    )
    columns[2].metric(
        "Graph relationships",
        query.get("relationship_count", 0),
    )
    columns[3].metric(
        "Latency",
        _format_latency(query.get("latency_seconds")),
    )

    st.markdown("**Retrieval Details**")
    _render_retrieval_metrics(query)

    st.divider()
    _render_query_evaluation_sections(query)

    st.caption(
        f"Timestamp: "
        f"{_format_session_timestamp(query.get('timestamp'))}"
    )

    if query.get("graph_extraction_error", False):
        st.warning(
            "Knowledge graph extraction failed for this query."
        )


def _render_recent_query_activity(queries: list) -> None:
    """Display the five most recent queries in chronological order."""
    st.subheader("5. Recent Query Activity")

    if not queries:
        st.info(
            "No queries have been recorded in this session yet."
        )
        return

    # Keep the five most recent records in their original order.
    recent_queries = queries[-5:]

    st.caption(
        f"Showing {len(recent_queries)} most recent queries "
        "in chronological order. Expand a question to inspect "
        "its individual metrics and evaluation reasons."
    )

    for index, query in enumerate(recent_queries, start=1):
        expander_title = _get_query_expander_title(
            query,
            index,
        )

        with st.expander(
            expander_title,
            expanded=False,
        ):
            _render_recent_query(query)


# ---------------------------------------------------------------------
# Main monitoring dashboard
# ---------------------------------------------------------------------


def render_monitoring(
    session_id: str,
    session_manager=None,
) -> None:
    """
    Render monitoring information for the current session only.

    Query and ingestion metrics remain local to the active Streamlit
    session and are not presented as persistent monitoring data.
    """
    st.title("Application Monitoring")
    st.caption(
        "Activity and performance metrics for the current anonymous session."
    )

    if not session_id:
        st.error("No active session is available.")
        return

    metrics = _get_metrics(session_id)

    _render_session_details(
        session_id,
        session_manager,
        len(metrics["queries"]),
    )

    st.divider()
    _render_ingestion_section(metrics["ingestions"])

    st.divider()
    _render_ingested_documents(metrics["ingestions"])

    st.divider()
    _render_query_performance(metrics["queries"])

    st.divider()
    _render_recent_query_activity(metrics["queries"])

    st.divider()
    st.caption(
        "These frontend metrics are held in Streamlit session state. "
        "They are useful for the current session but are not a persistent "
        "cross-replica monitoring store."
    )
