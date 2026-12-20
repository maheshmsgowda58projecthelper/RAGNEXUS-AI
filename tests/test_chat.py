
"""Tests for the Streamlit chat interface."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

from frontend import chat


class MockColumn:
    """Mock Streamlit column context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _make_upload_streamlit(session_state, uploaded_files):
    """Create a minimal Streamlit mock for document upload tests."""
    return SimpleNamespace(
        session_state=session_state,
        expander=lambda *_args, **_kwargs: nullcontext(),
        file_uploader=MagicMock(return_value=uploaded_files),
        button=MagicMock(return_value=True),
        spinner=lambda *_args, **_kwargs: nullcontext(),
        error=MagicMock(),
        success=MagicMock(),
        warning=MagicMock(),
        rerun=MagicMock(),
    )


def _make_uploaded_file(name, content):
    """Create a minimal uploaded-file mock."""
    return SimpleNamespace(
        name=name,
        getvalue=lambda: content,
    )


def _make_existing_messages():
    """Build chat history containing an answer-specific knowledge graph."""
    return [
        {
            "role": "user",
            "content": "What is Python?",
        },
        {
            "role": "assistant",
            "content": "Python is a programming language.",
            "question": "What is Python?",
            "answer": "Python is a programming language.",
            "sources": [{"filename": "old.pdf"}],
            "citations": ["C1"],
            "graph_data": {
                "nodes": [{"id": "python"}],
                "relationships": [],
            },
            "message_id": "old-message-1",
        },
    ]


def test_answer_graph_expander_renders_answer_specific_data(monkeypatch):
    """Render the graph using the supplied answer's data and identifiers."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(
        expander=MagicMock(return_value=nullcontext())
    )
    render_graph = MagicMock()

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(chat, "render_answer_graph", render_graph)

    graph_data = {"nodes": [{"id": "python"}], "relationships": []}
    sources = [{"filename": "report.pdf"}]

    chat._render_answer_graph_expander(
        graph_data=graph_data,
        question="What is Python?",
        sources=sources,
        session_id="session-1",
        message_id="message-1",
    )

    streamlit.expander.assert_called_once_with(
        "See Knowledge Graph",
        expanded=False,
    )
    render_graph.assert_called_once_with(
        graph_data=graph_data,
        question="What is Python?",
        sources=sources,
        key="session-1_message-1",
    )


def test_chat_history_renders_each_answer_graph_independently(monkeypatch):
    """Keep each historical answer associated with its own graph."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(
        chat_message=lambda _role: nullcontext(),
        expander=lambda *_args, **_kwargs: nullcontext(),
        markdown=MagicMock(),
        write=MagicMock(),
        caption=MagicMock(),
    )
    render_sources = MagicMock()
    render_graph = MagicMock()

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(chat, "_render_sources", render_sources)
    monkeypatch.setattr(
        chat,
        "_render_answer_graph_expander",
        render_graph,
    )

    first_graph = {"nodes": [{"id": "python"}], "relationships": []}
    second_graph = {
        "nodes": [{"id": "langchain"}],
        "relationships": [],
    }

    messages = [
        {
            "role": "assistant",
            "content": (
                "Python answer"
                "【5bd738774a136b0e68a7de501aeadab279e4a4ab2c6a13896a1fae70e1a4e910:8】"
            ),
            "question": "What is Python?",
            "sources": [{"filename": "python.pdf"}],
            "citations": ["C1"],
            "graph_data": first_graph,
            "message_id": "message-1",
        },
        {
            "role": "assistant",
            "content": "LangChain answer",
            "question": "What is LangChain?",
            "sources": [{"filename": "langchain.pdf"}],
            "citations": ["C2"],
            "graph_data": second_graph,
            "message_id": "message-2",
        },
    ]

    chat._render_chat_history(messages, "session-1")

    assert render_graph.call_count == 2
    assert render_graph.call_args_list[0].kwargs == {
        "graph_data": first_graph,
        "question": "What is Python?",
        "sources": messages[0]["sources"],
        "session_id": "session-1",
        "message_id": "message-1",
    }
    assert render_graph.call_args_list[1].kwargs == {
        "graph_data": second_graph,
        "question": "What is LangChain?",
        "sources": messages[1]["sources"],
        "session_id": "session-1",
        "message_id": "message-2",
    }
    assert streamlit.markdown.call_args_list[0].args[0] == (
        "Python answer"
    )


def test_new_answer_renders_its_own_graph(monkeypatch):
    """Render the newly generated answer's graph and return its data."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(
        chat_message=lambda _role: nullcontext(),
        spinner=lambda _message: nullcontext(),
        expander=lambda *_args, **_kwargs: nullcontext(),
        columns=lambda count: [MockColumn() for _ in range(count)],
        metric=MagicMock(),
        divider=MagicMock(),
        markdown=MagicMock(),
        write=MagicMock(),
        caption=MagicMock(),
        warning=MagicMock(),
    )
    result = {
        "answer": (
            "Python is a programming language. "
            "【5bd738774a136b0e68a7de501aeadab279e4a4ab2c6a13896a1fae70e1a4e910:8】"
        ),
        "sources": [{"filename": "python.pdf"}],
        "citations": ["C1"],
        "graph_data": {
            "nodes": [{"id": "python"}],
            "relationships": [],
        },
    }
    render_sources = MagicMock()
    render_graph = MagicMock()
    message_id = UUID("12345678-1234-5678-1234-567812345678")

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(
        chat,
        "run_rag",
        MagicMock(return_value=result),
    )
    monkeypatch.setattr(chat, "_render_sources", render_sources)
    monkeypatch.setattr(
        chat,
        "_render_answer_graph_expander",
        render_graph,
    )
    monkeypatch.setattr(chat, "uuid4", lambda: message_id)

    response = chat._generate_and_display_answer(
        session_id="session-1",
        rag_graph=MagicMock(),
        question="What is Python?",
        history="",
    )

    assert response["answer"] == result["answer"]
    assert response["graph_data"] == result["graph_data"]
    assert response["message_id"] == str(message_id)
    streamlit.markdown.assert_any_call(
        "Python is a programming language. "
    )

    render_graph.assert_called_once_with(
        graph_data=result["graph_data"],
        question="What is Python?",
        sources=result["sources"],
        session_id="session-1",
        message_id=str(message_id),
    )


def test_render_uploaded_documents_shows_session_files(monkeypatch):
    """Display uploaded filenames belonging to the active session."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(
        session_state={
            "uploaded_documents_session-1": [
                "resume.pdf",
                "projects.pdf",
            ],
        },
        expander=lambda _label, expanded=False: nullcontext(),
        markdown=MagicMock(),
        caption=MagicMock(),
    )

    monkeypatch.setattr(chat, "st", streamlit)

    chat._render_uploaded_documents("session-1")

    assert streamlit.markdown.call_count == 2
    streamlit.markdown.assert_any_call("- resume.pdf")
    streamlit.markdown.assert_any_call("- projects.pdf")


def test_render_uploaded_documents_shows_empty_state(monkeypatch):
    """Show a message when the session has no uploaded documents."""
    # pylint: disable=protected-access
    streamlit = SimpleNamespace(
        session_state={},
        expander=lambda _label, expanded=False: nullcontext(),
        markdown=MagicMock(),
        caption=MagicMock(),
    )

    monkeypatch.setattr(chat, "st", streamlit)

    chat._render_uploaded_documents("session-1")

    streamlit.caption.assert_called_once_with(
        "No documents have been uploaded yet."
    )


def test_document_replacement_preserves_existing_session_and_chat(
    monkeypatch,
):
    """Replace documents without changing session or historical chat data."""
    # pylint: disable=protected-access
    session_id = "session-1"
    messages = _make_existing_messages()
    original_messages = list(messages)
    original_graph = messages[1]["graph_data"]

    session_state = {
        "session_id": session_id,
        "chat_messages_session-1": messages,
        "uploaded_documents_session-1": ["old.pdf"],
    }

    uploaded_files = [
        _make_uploaded_file("new.txt", b"New document content")
    ]
    streamlit = _make_upload_streamlit(
        session_state,
        uploaded_files,
    )

    ingestion = MagicMock()
    ingestion.ingest_files.return_value = [
        {
            "filename": "new.txt",
            "chunks": 2,
            "entities": 1,
            "relationships": 0,
        }
    ]

    lifecycle = MagicMock()
    record_ingestion = MagicMock()

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(chat, "record_ingestion", record_ingestion)

    chat._render_upload_section(
        session_id,
        ingestion,
        lifecycle,
    )

    ingestion.ingest_files.assert_called_once()
    actual_session_id = ingestion.ingest_files.call_args.args[0]
    temporary_paths = ingestion.ingest_files.call_args.args[1]

    assert actual_session_id == session_id
    assert len(temporary_paths) == 1
    assert temporary_paths[0].name == "new.txt"

    assert session_state["session_id"] == session_id
    assert session_state["chat_messages_session-1"] == original_messages
    assert (
        session_state["chat_messages_session-1"][1]["graph_data"]
        is original_graph
    )
    assert session_state["uploaded_documents_session-1"] == ["new.txt"]

    lifecycle.touch.assert_called_once_with(session_id)
    lifecycle.create_session.assert_not_called()
    lifecycle.end_session.assert_not_called()
    lifecycle.schedule_cleanup.assert_not_called()

    record_ingestion.assert_called_once()
    streamlit.rerun.assert_called_once()


def test_failed_document_replacement_preserves_previous_session_data(
    monkeypatch,
):
    """Keep existing documents, history and graphs after ingestion failure."""
    # pylint: disable=protected-access
    session_id = "session-1"
    messages = _make_existing_messages()
    original_graph = messages[1]["graph_data"]

    session_state = {
        "session_id": session_id,
        "chat_messages_session-1": messages,
        "uploaded_documents_session-1": ["old.pdf"],
    }

    uploaded_files = [
        _make_uploaded_file("replacement.pdf", b"Replacement content")
    ]
    streamlit = _make_upload_streamlit(
        session_state,
        uploaded_files,
    )

    ingestion = MagicMock()
    ingestion.ingest_files.side_effect = RuntimeError(
        "Staging failed."
    )

    lifecycle = MagicMock()

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(chat, "record_ingestion", MagicMock())

    chat._render_upload_section(
        session_id,
        ingestion,
        lifecycle,
    )

    ingestion.ingest_files.assert_called_once()

    assert session_state["session_id"] == session_id
    assert session_state["uploaded_documents_session-1"] == ["old.pdf"]
    assert session_state["chat_messages_session-1"] is messages
    assert session_state["chat_messages_session-1"][1]["graph_data"] is (
        original_graph
    )

    lifecycle.touch.assert_called_once_with(session_id)
    lifecycle.create_session.assert_not_called()
    lifecycle.end_session.assert_not_called()
    lifecycle.schedule_cleanup.assert_not_called()

    streamlit.error.assert_called_once()
    streamlit.rerun.assert_not_called()


def test_zero_chunk_replacement_preserves_previous_documents(
    monkeypatch,
):
    """Do not update the visible document list when ingestion indexes no chunks."""
    # pylint: disable=protected-access
    session_id = "session-1"
    messages = _make_existing_messages()

    session_state = {
        "session_id": session_id,
        "chat_messages_session-1": messages,
        "uploaded_documents_session-1": ["old.pdf"],
    }

    uploaded_files = [
        _make_uploaded_file("empty.txt", b"")
    ]
    streamlit = _make_upload_streamlit(
        session_state,
        uploaded_files,
    )

    ingestion = MagicMock()
    ingestion.ingest_files.return_value = [
        {
            "filename": "empty.txt",
            "chunks": 0,
            "entities": 0,
            "relationships": 0,
        }
    ]

    lifecycle = MagicMock()

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(chat, "record_ingestion", MagicMock())

    chat._render_upload_section(
        session_id,
        ingestion,
        lifecycle,
    )

    assert session_state["session_id"] == session_id
    assert session_state["uploaded_documents_session-1"] == ["old.pdf"]
    assert session_state["chat_messages_session-1"] is messages

    lifecycle.create_session.assert_not_called()
    lifecycle.end_session.assert_not_called()

    streamlit.error.assert_called_once()
    streamlit.rerun.assert_not_called()


def test_monitoring_failure_does_not_fail_successful_document_replacement(
    monkeypatch,
):
    """Keep a committed replacement successful when monitoring recording fails."""
    # pylint: disable=protected-access
    session_id = "session-1"
    messages = _make_existing_messages()
    original_graph = messages[1]["graph_data"]

    session_state = {
        "session_id": session_id,
        "chat_messages_session-1": messages,
        "uploaded_documents_session-1": ["old.pdf"],
    }

    uploaded_files = [
        _make_uploaded_file("new.pdf", b"New document content")
    ]
    streamlit = _make_upload_streamlit(
        session_state,
        uploaded_files,
    )

    ingestion = MagicMock()
    ingestion.ingest_files.return_value = [
        {
            "filename": "new.pdf",
            "chunks": 3,
            "entities": 2,
            "relationships": 1,
        }
    ]

    lifecycle = MagicMock()
    record_ingestion = MagicMock(
        side_effect=RuntimeError("Monitoring service unavailable.")
    )

    monkeypatch.setattr(chat, "st", streamlit)
    monkeypatch.setattr(chat, "record_ingestion", record_ingestion)

    chat._render_upload_section(
        session_id,
        ingestion,
        lifecycle,
    )

    ingestion.ingest_files.assert_called_once()
    assert ingestion.ingest_files.call_args.args[0] == session_id

    record_ingestion.assert_called_once()

    assert session_state["session_id"] == session_id
    assert session_state["uploaded_documents_session-1"] == ["new.pdf"]
    assert session_state["chat_messages_session-1"] is messages
    assert (
        session_state["chat_messages_session-1"][1]["graph_data"]
        is original_graph
    )

    assert "ingestion_notice" in session_state
    assert "successfully replaced" in session_state["ingestion_notice"]
    assert "3 chunks" in session_state["ingestion_notice"]
    assert "chat history" in session_state["ingestion_notice"]

    lifecycle.touch.assert_called_once_with(session_id)
    lifecycle.create_session.assert_not_called()
    lifecycle.end_session.assert_not_called()
    lifecycle.schedule_cleanup.assert_not_called()

    streamlit.error.assert_not_called()
    streamlit.rerun.assert_called_once()
