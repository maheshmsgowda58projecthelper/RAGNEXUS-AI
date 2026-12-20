
"""Streamlit chat interface for the session-isolated Self-RAG application."""

import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import streamlit as st

from backend.config import get_settings
from backend.graph import run_rag
from frontend.chat_evaluation import (
    evaluate_chat_response,
    render_chat_evaluations,
)
from frontend.graph_visualization import render_answer_graph
from frontend.monitoring import record_ingestion, record_query

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class ChatDependencies:
    """Shared dependencies required by the chat interface."""

    session_lifecycle: object = None
    semantic_cache: object = None
    vector_store: object = None


SESSION_UI_STATE_NAMES = (
    "chat_messages",
    "chat_input",
    "document_uploader",
    "ingest_button",
    "end_session",
    "uploaded_documents",
)


def _is_semantic_cache_hit(result: dict) -> bool:
    """Recognize a semantic cache hit from either result indicator."""
    return (
        result.get("cache_hit") is True
        or result.get("cache_status") == "HIT"
    )


def _clean_display_answer(answer: str) -> str:
    """Hide internal document citation IDs from displayed answers."""
    return re.sub(
        r"【[0-9a-fA-F]{32,}:\d+】",
        "",
        answer,
    )


def _state_key(name: str, session_id: str) -> str:
    """Return a session-specific Streamlit state key."""
    return f"{name}_{session_id}"


def _clear_session_ui_state(session_id: str) -> None:
    """Remove UI state owned by one session without touching other sessions."""
    for state_name in SESSION_UI_STATE_NAMES:
        st.session_state.pop(
            _state_key(state_name, session_id),
            None,
        )

    st.session_state.pop(
        _state_key("monitoring_metrics", session_id),
        None,
    )


def _get_messages(session_id: str) -> list[dict]:
    """Get chat history belonging to the active session."""
    key = _state_key("chat_messages", session_id)

    if key not in st.session_state:
        st.session_state[key] = []

    return st.session_state[key]


def _format_chat_history(messages: list[dict]) -> str:
    """Convert previous messages into the format expected by run_rag."""
    history = []

    for message in messages:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "")
        history.append(f"{role}: {content}")

    return "\n".join(history)


def _render_performance_expanders(result: dict) -> None:
    """Display timing and semantic-cache details for one assistant answer."""
    cache_status = result.get("cache_status")

    if _is_semantic_cache_hit(result):
        cache_status = "HIT"
    elif cache_status not in {"HIT", "MISS", "DISABLED", "ERROR"}:
        cache_status = "UNKNOWN"

    retrieval_seconds = float(
        result.get("retrieval_seconds") or 0.0
    )
    generation_seconds = float(
        result.get("generation_seconds") or 0.0
    )
    total_seconds = float(
        result.get("total_seconds") or 0.0
    )

    with st.expander("Time taken", expanded=False):
        if cache_status == "HIT":
            st.write(
                "Retrieval time: **Skipped — semantic cache HIT**"
            )
            st.write(
                "Generation time: **Skipped — cached answer returned**"
            )
        elif cache_status == "UNKNOWN":
            st.caption(
                "Timing details are unavailable for this older answer."
            )
        else:
            st.write(
                f"Retrieval time: **{retrieval_seconds:.3f} s**"
            )
            st.write(
                f"Generation time: **{generation_seconds:.3f} s**"
            )

        st.write(
            f"Total workflow time: **{total_seconds:.3f} s**"
        )

    with st.expander("Semantic cache", expanded=False):
        st.write(f"Cache status: **{cache_status}**")

        cache_messages = {
            "HIT": (
                "Redis returned a cached answer; "
                "document retrieval and LLM generation were skipped."
            ),
            "MISS": (
                "No matching cached answer was found. "
                "The RAG workflow ran normally."
            ),
            "DISABLED": (
                "The semantic cache is not configured."
            ),
            "ERROR": (
                "Cache lookup failed. "
                "The RAG workflow continued without a cache result."
            ),
            "UNKNOWN": (
                "Cache status was not recorded for this answer."
            ),
        }

        st.caption(cache_messages[cache_status])


def _render_sources(
    sources: list[dict],
    citations: list[str],
) -> None:
    """Display retrieved source filenames and page numbers."""
    if not sources and not citations:
        st.caption("No source citations were returned.")
        return

    with st.expander("View sources and citations"):
        for index, source in enumerate(sources, start=1):
            filename = source.get("filename", "Unknown file")
            page = source.get("page")

            page_label = (
                f"Page {page}"
                if page is not None
                else "Page not available"
            )

            st.markdown(
                f"**{index}. {filename}** — {page_label}"
            )


def _render_answer_graph_expander(
    graph_data: dict,
    question: str,
    sources: list[dict],
    session_id: str,
    message_id: str,
) -> None:
    """Render an answer-specific knowledge graph inside its expander."""
    with st.expander("See Knowledge Graph", expanded=False):
        render_answer_graph(
            graph_data=graph_data,
            question=question,
            sources=sources,
            key=f"{session_id}_{message_id}",
        )


def _write_uploaded_files(uploaded_files) -> list[Path]:
    """Write uploaded files into isolated temporary directories."""
    temporary_paths = []

    try:
        for uploaded_file in uploaded_files:
            filename = Path(uploaded_file.name).name

            temporary_directory = Path(
                tempfile.mkdtemp(prefix="selfrag_")
            )

            temporary_path = temporary_directory / filename
            temporary_paths.append(temporary_path)

            temporary_path.write_bytes(
                uploaded_file.getvalue()
            )

    except Exception:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

            if temporary_path.parent.exists():
                temporary_path.parent.rmdir()

        raise

    return temporary_paths


def _ingest_uploaded_files(
    session_id: str,
    uploaded_files,
    ingestion,
) -> list[dict]:
    """Atomically replace the active session corpus with one upload batch."""
    temporary_paths = _write_uploaded_files(uploaded_files)

    try:
        with st.spinner(
            f"Preparing and ingesting {len(temporary_paths)} document(s)..."
        ):
            results = ingestion.ingest_files(
                session_id,
                temporary_paths,
            )

    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

            if temporary_path.parent.exists():
                temporary_path.parent.rmdir()

    for result in results:
        filename = result.get(
            "filename",
            "Unknown file",
        )
        try:
            record_ingestion(
                session_id=session_id,
                filename=filename,
                chunks=int(result.get("chunks", 0)),
                entities=int(result.get("entities", 0)),
                relationships=int(result.get("relationships", 0)),
            )
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception(
                "Could not record ingestion metrics for %s in session %s.",
                filename,
                session_id,
            )

        extraction_errors = result.get(
            "graph_extraction_errors",
            0,
        )

        error_count = (
            extraction_errors
            if isinstance(extraction_errors, int)
            else len(extraction_errors)
        )

        if error_count:
            st.warning(
                f"{error_count} graph extraction issue(s) "
                f"occurred while ingesting {filename}."
            )

    return results


def _validate_session(
    session_id: str,
    session_lifecycle,
) -> bool:
    """Refresh session activity and reject invalid or expired sessions."""
    if not session_id:
        st.error("No active session is available.")
        return False

    if session_lifecycle is None:
        return True

    try:
        session_lifecycle.touch(session_id)

    except TimeoutError:
        st.error(
            "Your session has expired. Please start a new session."
        )
        return False

    except KeyError:
        st.error(
            "Your session could not be found. Please start a new session."
        )
        return False

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception(
            "Could not update session activity."
        )
        st.error("Could not verify your session.")
        return False

    return True


def _end_session(
    session_id: str,
    session_lifecycle,
) -> None:
    """Schedule cleanup and immediately transition to a fresh session."""
    if session_lifecycle is None:
        st.error("Session cleanup is not configured.")
        return

    try:
        session_lifecycle.end_session(session_id)
        _clear_session_ui_state(session_id)

        st.session_state.pop("session_id", None)
        st.session_state["session_notice"] = (
            "The previous session was ended. A new session is ready."
        )

        st.rerun()

    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Could not end session.")
        st.error("Could not schedule session cleanup.")


def _render_session_controls(
    session_id: str,
    session_lifecycle,
) -> None:
    """Render session information and the End Session control."""
    with st.sidebar:
        st.subheader("Session")
        st.caption(f"Session ID: {session_id}")

        if st.button(
            "End Session",
            type="secondary",
            width="stretch",
            key=_state_key("end_session", session_id),
        ):
            _end_session(
                session_id,
                session_lifecycle,
            )


def _render_upload_section(
    session_id: str,
    ingestion,
    session_lifecycle,
) -> None:
    """Replace documents in the current session without replacing the session."""
    with st.expander(
        "Upload and ingest documents",
        expanded=False,
    ):
        uploaded_files = st.file_uploader(
            "Choose documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key=_state_key("document_uploader", session_id),
            help="Supported formats: PDF, TXT and Markdown.",
        )

        if not st.button(
            "Ingest Documents",
            type="primary",
            disabled=not uploaded_files,
            key=_state_key("ingest_button", session_id),
        ):
            return

        invalid_files = [
            Path(item.name).name
            for item in uploaded_files
            if Path(item.name).suffix.lower()
            not in SUPPORTED_EXTENSIONS
        ]

        if invalid_files:
            st.error(
                "Unsupported file(s): "
                + ", ".join(invalid_files)
                + ". Upload PDF, TXT or Markdown files."
            )
            return

        if not _validate_session(
            session_id,
            session_lifecycle,
        ):
            return

        try:
            results = _ingest_uploaded_files(
                session_id,
                uploaded_files,
                ingestion,
            )

            total_chunks = sum(
                int(result.get("chunks", 0))
                for result in results
            )

            if not results or total_chunks == 0:
                st.error(
                    "No document content was indexed. "
                    "Your previous knowledge base remains active."
                )
                return

            st.session_state[
                _state_key("uploaded_documents", session_id)
            ] = [
                result.get("filename", "Unknown file")
                for result in results
                if result.get("filename")
            ]

            st.session_state["ingestion_notice"] = (
                "Knowledge base successfully replaced in the current session. "
                f"{len(results)} document(s) ingested across "
                f"{total_chunks} chunks. Your chat history and previous "
                "answer graphs have been preserved."
            )

            st.rerun()

        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.exception(
                "Document replacement failed for session %s.",
                session_id,
            )

            st.error(
                "Could not replace the knowledge base. "
                "The previous corpus should remain active if the "
                "ingestion transaction failed before activation. "
                f"Details: {exc}"
            )


def _render_uploaded_documents(session_id: str) -> None:
    """Display successfully ingested documents for the active session."""
    uploaded_documents = st.session_state.get(
        _state_key("uploaded_documents", session_id),
        [],
    )

    with st.expander(
        "Uploaded documents",
        expanded=False,
    ):
        if not uploaded_documents:
            st.caption(
                "No documents have been uploaded yet."
            )
            return

        for filename in uploaded_documents:
            st.markdown(f"- {filename}")


def _render_message(
    message: dict,
    session_id: str,
) -> None:
    """Render one chat message with its sources, metrics and graph."""
    role = message.get("role", "user")

    with st.chat_message(role):
        st.markdown(
            _clean_display_answer(
                message.get("content", "")
            )
        )

        if role != "assistant":
            return

        sources = message.get("sources", [])
        citations = message.get("citations", [])

        _render_performance_expanders(message)
        _render_sources(sources, citations)

        render_chat_evaluations(
            answer_evaluation=message.get(
                "answer_quality_evaluation",
                {},
            ),
            retrieval_evaluation=message.get(
                "retrieval_evaluation",
                {},
            ),
        )

        message_id = message.get("message_id")
        question = message.get("question")

        graph_data = message.get(
            "graph_data",
            {"nodes": [], "relationships": []},
        )

        if message_id and question:
            _render_answer_graph_expander(
                graph_data=graph_data,
                question=question,
                sources=sources,
                session_id=session_id,
                message_id=message_id,
            )


def _render_chat_history(
    messages: list[dict],
    session_id: str,
) -> None:
    """Render all previous conversation messages."""
    for message in messages:
        _render_message(
            message,
            session_id,
        )


def _generate_and_display_answer(
    session_id,
    rag_graph,
    question,
    history,
    chat_dependencies: ChatDependencies | None = None,
) -> dict:
    """Run RAG, restore or calculate metrics and display the answer."""
    chat_dependencies = chat_dependencies or ChatDependencies()

    with st.chat_message("assistant"):
        with st.spinner(
            "Searching documents and generating an answer..."
        ):
            result = run_rag(
                graph=rag_graph,
                session_id=session_id,
                question=question,
                chat_history=history,
                corpus_version="default",
            )

        answer = result.get("answer", "")
        sources = result.get("sources", [])
        citations = result.get("citations", [])

        (
            answer_evaluation,
            retrieval_evaluation,
        ) = evaluate_chat_response(
            question=question,
            result=result,
            semantic_cache=chat_dependencies.semantic_cache,
            session_id=session_id,
            vector_store=chat_dependencies.vector_store,
        )

        graph_data = result.get(
            "graph_data",
            {"nodes": [], "relationships": []},
        )

        message_id = str(uuid4())

        st.markdown(
            _clean_display_answer(
                answer or "The system did not return an answer."
            )
        )

        _render_performance_expanders(result)
        _render_sources(sources, citations)

        render_chat_evaluations(
            answer_evaluation=answer_evaluation,
            retrieval_evaluation=retrieval_evaluation,
        )

        if answer:
            _render_answer_graph_expander(
                graph_data=graph_data,
                question=question,
                sources=sources,
                session_id=session_id,
                message_id=message_id,
            )

    return {
        "result": result,
        "answer": answer,
        "sources": sources,
        "citations": citations,
        "graph_data": graph_data,
        "message_id": message_id,
        "answer_quality_evaluation": answer_evaluation,
        "retrieval_evaluation": retrieval_evaluation,
    }


def _append_assistant_message(
    messages: list[dict],
    question: str,
    query_id: str,
    response: dict,
) -> None:
    """Append the generated answer and its metadata to chat history."""
    result = response["result"]
    cache_hit = _is_semantic_cache_hit(result)

    messages.append({
        "role": "assistant",
        "content": response["answer"],
        "answer": response["answer"],
        "question": question,
        "query_id": query_id,
        "sources": response["sources"],
        "citations": response["citations"],
        "graph_data": response["graph_data"],
        "answer_quality_evaluation": (
            response["answer_quality_evaluation"]
        ),
        "retrieval_evaluation": (
            response["retrieval_evaluation"]
        ),
        "cache_hit": cache_hit,
        "cache_status": (
            "HIT"
            if cache_hit
            else result.get("cache_status", "UNKNOWN")
        ),
        "retrieval_seconds": result.get(
            "retrieval_seconds",
            0.0,
        ),
        "retrieved_count": result.get(
            "retrieved_count",
            0,
        ),
        "generation_seconds": result.get(
            "generation_seconds",
            0.0,
        ),
        "total_seconds": result.get(
            "total_seconds",
            0.0,
        ),
        "grounded": result.get("grounded", False),
        "answer_relevant": result.get(
            "answer_relevant",
            False,
        ),
        "corpus_version": result.get("corpus_version"),
        "corpus_generation": result.get("corpus_generation"),
        "message_id": response["message_id"],
    })


def _record_chat_query(
    session_id: str,
    question: str,
    query_id: str,
    response: dict,
) -> None:
    """Record the completed query and evaluation metrics in Monitoring."""
    result = response["result"]
    graph_data = response["graph_data"] or {}

    record_query(
        session_id=session_id,
        latency_seconds=float(
            result.get("total_seconds") or 0.0
        ),
        cache_hit=_is_semantic_cache_hit(result),
        source_count=len(response["sources"]),
        retrieval_data={
            "query_id": query_id,
            "question": question,
            "answer": response["answer"],
            "retrieved_count": int(
                result.get("retrieved_count", 0)
            ),
            "top_k": get_settings().retrieval_top_k,
            "cache_status": (
                "HIT"
                if _is_semantic_cache_hit(result)
                else result.get("cache_status", "UNKNOWN")
            ),
            "entity_count": len(
                graph_data.get("nodes", [])
            ),
            "relationship_count": len(
                graph_data.get("relationships", [])
            ),
            "graph_extraction_error": result.get(
                "graph_extraction_error",
                False,
            ),
            "answer_quality_evaluation": (
                response["answer_quality_evaluation"]
            ),
            "retrieval_evaluation": (
                response["retrieval_evaluation"]
            ),
        },
    )


def _process_question(
    session_id: str,
    rag_graph,
    question: str,
    messages: list[dict],
    chat_dependencies: ChatDependencies,
) -> None:
    """Process a new question and append its answer to chat history."""
    query_id = str(uuid4())

    messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    history = _format_chat_history(
        messages[:-1]
    )

    try:
        response = _generate_and_display_answer(
            session_id,
            rag_graph,
            question,
            history,
            chat_dependencies,
        )

        _append_assistant_message(
            messages,
            question,
            query_id,
            response,
        )

        _record_chat_query(
            session_id,
            question,
            query_id,
            response,
        )

    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception("RAG query failed.")

        st.error(
            f"Could not process your question: {exc}"
        )

        messages.append({
            "role": "assistant",
            "content": (
                "I encountered an error while processing "
                "your question. Please try again."
            ),
        })


def render_chat(
    session_id: str,
    ingestion,
    rag_graph,
    chat_dependencies: ChatDependencies | None = None,
) -> None:
    """Render the complete chat interface for one anonymous session."""
    chat_dependencies = chat_dependencies or ChatDependencies()
    session_lifecycle = chat_dependencies.session_lifecycle

    if not _validate_session(
        session_id,
        session_lifecycle,
    ):
        return

    messages = _get_messages(session_id)

    notice = st.session_state.pop(
        "session_notice",
        None,
    )

    if notice:
        st.success(notice)

    ingestion_notice = st.session_state.pop(
        "ingestion_notice",
        None,
    )

    if ingestion_notice:
        st.success(ingestion_notice)

    _render_session_controls(
        session_id,
        session_lifecycle,
    )

    _render_upload_section(
        session_id,
        ingestion,
        session_lifecycle,
    )

    _render_uploaded_documents(session_id)

    st.divider()

    _render_chat_history(
        messages,
        session_id,
    )

    question = st.chat_input(
        "Ask a question about your uploaded documents...",
        key=_state_key("chat_input", session_id),
    )

    if question:
        _process_question(
            session_id,
            rag_graph,
            question,
            messages,
            chat_dependencies,
        )
