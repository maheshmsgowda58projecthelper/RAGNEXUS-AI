
"""Tests for generation-based session-isolated SQLite FTS5 storage."""

# Pytest fixture parameters intentionally reuse fixture function names.
# pylint: disable=redefined-outer-name

from uuid import uuid4

import sqlite3
import pytest

from langchain_core.documents import Document

from backend.retriever import SessionKeywordStore


def make_document(content, document_id, file_document_id):
    """Create a document with the metadata required by the keyword store."""
    return Document(
        page_content=content,
        metadata={
            "document_id": document_id,
            "file_document_id": file_document_id,
        },
    )


@pytest.fixture
def keyword_store(tmp_path):
    """Create an isolated SQLite FTS5 keyword store."""
    store = SessionKeywordStore(
        database_path=str(tmp_path / "keyword-index.sqlite3")
    )

    yield store

    store.close()


def test_stage_generation_creates_separate_keyword_index(keyword_store):
    """Stage a generation without modifying legacy keyword records."""
    session_id = str(uuid4())
    generation_id = str(uuid4())

    keyword_store.add_documents(
        session_id,
        [
            make_document(
                "Legacy Python document",
                "legacy-1",
                "legacy-file",
            ),
        ],
    )

    staged_count = keyword_store.stage_generation(
        session_id,
        generation_id,
        [
            make_document(
                "New generation Python document",
                "generation-1",
                "new-file",
            ),
            make_document(
                "Another generation document",
                "generation-2",
                "new-file",
            ),
        ],
    )

    legacy_documents = keyword_store.get_all_documents(session_id)

    generation_documents = keyword_store.get_all_documents(
        session_id,
        generation_id=generation_id,
    )

    assert staged_count == 2
    assert len(legacy_documents) == 1
    assert legacy_documents[0].metadata["document_id"] == "legacy-1"

    assert len(generation_documents) == 2
    assert {
        document.metadata["document_id"]
        for document in generation_documents
    } == {"generation-1", "generation-2"}

    assert all(
        document.metadata["session_id"] == session_id
        for document in generation_documents
    )


def test_generations_are_isolated_within_same_session(keyword_store):
    """Keep multiple generations independent within one session."""
    session_id = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    keyword_store.stage_generation(
        session_id,
        first_generation,
        [
            make_document(
                "Python programming language",
                "python-1",
                "python-file",
            ),
        ],
    )

    keyword_store.stage_generation(
        session_id,
        second_generation,
        [
            make_document(
                "Java enterprise application",
                "java-1",
                "java-file",
            ),
        ],
    )

    first_results = keyword_store.get_all_documents(
        session_id,
        generation_id=first_generation,
    )

    second_results = keyword_store.get_all_documents(
        session_id,
        generation_id=second_generation,
    )

    assert len(first_results) == 1
    assert len(second_results) == 1

    assert first_results[0].metadata["document_id"] == "python-1"
    assert second_results[0].metadata["document_id"] == "java-1"


def test_keyword_search_uses_requested_generation(keyword_store):
    """Search only the generation explicitly requested."""
    session_id = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    keyword_store.stage_generation(
        session_id,
        first_generation,
        [
            make_document(
                "Python programming language",
                "python-1",
                "python-file",
            ),
        ],
    )

    keyword_store.stage_generation(
        session_id,
        second_generation,
        [
            make_document(
                "Java enterprise application",
                "java-1",
                "java-file",
            ),
        ],
    )

    first_results = keyword_store.keyword_search(
        session_id,
        "Python",
        generation_id=first_generation,
    )

    second_results = keyword_store.keyword_search(
        session_id,
        "Java",
        generation_id=second_generation,
    )

    assert len(first_results) == 1
    assert len(second_results) == 1

    assert first_results[0].metadata["document_id"] == "python-1"
    assert second_results[0].metadata["document_id"] == "java-1"

    assert all(
        document.metadata["document_id"] != "java-1"
        for document in first_results
    )

    assert all(
        document.metadata["document_id"] != "python-1"
        for document in second_results
    )


def test_generation_search_does_not_return_legacy_documents(keyword_store):
    """Keep generation searches separate from legacy keyword records."""
    session_id = str(uuid4())
    generation_id = str(uuid4())

    keyword_store.add_documents(
        session_id,
        [
            make_document(
                "Python legacy document",
                "legacy-1",
                "legacy-file",
            ),
        ],
    )

    keyword_store.stage_generation(
        session_id,
        generation_id,
        [
            make_document(
                "Python generation document",
                "generation-1",
                "generation-file",
            ),
        ],
    )

    legacy_results = keyword_store.keyword_search(
        session_id,
        "Python",
    )

    generation_results = keyword_store.keyword_search(
        session_id,
        "Python",
        generation_id=generation_id,
    )

    assert len(legacy_results) == 1
    assert len(generation_results) == 1

    assert legacy_results[0].metadata["document_id"] == "legacy-1"
    assert generation_results[0].metadata["document_id"] == "generation-1"


def test_generation_reloads_after_reopening_database(tmp_path):
    """Load a staged generation after reopening the SQLite database."""
    database_path = str(tmp_path / "keyword-index.sqlite3")
    session_id = str(uuid4())
    generation_id = str(uuid4())

    first_store = SessionKeywordStore(database_path)

    first_store.stage_generation(
        session_id,
        generation_id,
        [
            make_document(
                "Persistent Python generation document",
                "generation-1",
                "generation-file",
            ),
        ],
    )

    first_store.close()

    second_store = SessionKeywordStore(database_path)

    try:
        results = second_store.keyword_search(
            session_id,
            "Persistent Python",
            generation_id=generation_id,
        )

        all_documents = second_store.get_all_documents(
            session_id,
            generation_id=generation_id,
        )

        assert len(results) == 1
        assert results[0].metadata["document_id"] == "generation-1"
        assert results[0].metadata["session_id"] == session_id

        assert len(all_documents) == 1
        assert all_documents[0].page_content == (
            "Persistent Python generation document"
        )
    finally:
        second_store.close()


def test_delete_generation_preserves_other_generations(keyword_store):
    """Delete one generation without affecting another generation."""
    session_id = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    keyword_store.stage_generation(
        session_id,
        first_generation,
        [
            make_document(
                "First generation Python document",
                "first-1",
                "first-file",
            ),
        ],
    )

    keyword_store.stage_generation(
        session_id,
        second_generation,
        [
            make_document(
                "Second generation Java document",
                "second-1",
                "second-file",
            ),
        ],
    )

    deleted_count = keyword_store.delete_generation(
        session_id,
        first_generation,
    )

    first_results = keyword_store.get_all_documents(
        session_id,
        generation_id=first_generation,
    )

    second_results = keyword_store.get_all_documents(
        session_id,
        generation_id=second_generation,
    )

    assert deleted_count == 1
    assert first_results == []

    assert len(second_results) == 1
    assert second_results[0].metadata["document_id"] == "second-1"


def test_delete_generation_returns_zero_for_missing_generation(keyword_store):
    """Return zero when the requested generation does not exist."""
    deleted_count = keyword_store.delete_generation(
        str(uuid4()),
        str(uuid4()),
    )

    assert deleted_count == 0


def test_delete_session_removes_all_generations(keyword_store):
    """Remove legacy and generation records for one session only."""
    first_session = str(uuid4())
    second_session = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    keyword_store.add_documents(
        first_session,
        [
            make_document(
                "Legacy Python document",
                "legacy-1",
                "legacy-file",
            ),
        ],
    )

    keyword_store.stage_generation(
        first_session,
        first_generation,
        [
            make_document(
                "First generation Python document",
                "first-1",
                "first-file",
            ),
        ],
    )

    keyword_store.stage_generation(
        first_session,
        second_generation,
        [
            make_document(
                "Second generation Java document",
                "second-1",
                "second-file",
            ),
        ],
    )

    other_generation_id = str(uuid4())
    keyword_store.stage_generation(
        second_session,
        other_generation_id,
        [
            make_document(
                "Other session document",
                "other-1",
                "other-file",
            ),
        ],
    )

    keyword_store.delete_session(first_session)

    assert keyword_store.get_all_documents(first_session) == []
    assert keyword_store.get_all_documents(
        first_session,
        generation_id=first_generation,
    ) == []
    assert keyword_store.get_all_documents(
        first_session,
        generation_id=second_generation,
    ) == []

    assert keyword_store.keyword_search(
        second_session,
        "document",
        generation_id=other_generation_id,
    )

def test_stage_generation_rejects_empty_documents(keyword_store):
    """Reject an empty generation without creating records."""
    session_id = str(uuid4())
    generation_id = str(uuid4())

    with pytest.raises(
        ValueError,
        match="without document chunks",
    ):
        keyword_store.stage_generation(
            session_id,
            generation_id,
            [],
        )

    assert keyword_store.get_all_documents(
        session_id,
        generation_id=generation_id,
    ) == []


def test_stage_generation_rejects_invalid_generation_id(keyword_store):
    """Reject an invalid generation identifier."""
    with pytest.raises(
        ValueError,
        match="Invalid generation ID",
    ):
        keyword_store.stage_generation(
            str(uuid4()),
            "invalid-generation",
            [
                make_document(
                    "Python programming",
                    "chunk-1",
                    "file-1",
                ),
            ],
        )


def test_generation_search_rejects_invalid_generation_id(keyword_store):
    """Reject an invalid generation identifier during retrieval."""
    with pytest.raises(
        ValueError,
        match="Invalid generation ID",
    ):
        keyword_store.keyword_search(
            str(uuid4()),
            "Python",
            generation_id="invalid-generation",
        )


def test_stage_generation_rejects_duplicate_generation(keyword_store):
    """Prevent accidentally overwriting an existing generation."""
    session_id = str(uuid4())
    generation_id = str(uuid4())

    keyword_store.stage_generation(
        session_id,
        generation_id,
        [
            make_document(
                "Original Python generation",
                "original-1",
                "original-file",
            ),
        ],
    )

    with pytest.raises(
        ValueError,
        match="already exists",
    ):
        keyword_store.stage_generation(
            session_id,
            generation_id,
            [
                make_document(
                    "Replacement Java generation",
                    "replacement-1",
                    "replacement-file",
                ),
            ],
        )

    results = keyword_store.get_all_documents(
        session_id,
        generation_id=generation_id,
    )

    assert len(results) == 1
    assert results[0].metadata["document_id"] == "original-1"


def test_failed_generation_insert_rolls_back(keyword_store, monkeypatch):
    """Roll back a generation when SQLite insertion fails."""
    session_id = str(uuid4())
    generation_id = str(uuid4())
    original_connect = getattr(keyword_store, "_connect")

    monkeypatch.setattr(
       type(keyword_store),
        "_connect",
        lambda self: failing_connect(),
    )

    class FailingConnection:
        """Delegate SQLite operations while simulating an insert failure."""

        def __init__(self, connection):
            """Keep the underlying SQLite connection."""
            self.connection = connection

        def __enter__(self):
            """Enter the underlying connection context."""
            self.connection.__enter__()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            """Delegate commit or rollback to SQLite."""
            return self.connection.__exit__(
                exc_type,
                exc_value,
                traceback,
            )

        def __getattr__(self, name):
            """Delegate other connection attributes."""
            return getattr(self.connection, name)

        def executemany(self, sql, parameters):
            """Fail generation inserts to test transaction rollback."""
            if "keyword_generations" in sql:
                raise sqlite3.OperationalError(
                    "Simulated generation insertion failure"
                )

            return self.connection.executemany(sql, parameters)

    def failing_connect():
        """Return a connection that fails generation inserts."""
        return FailingConnection(original_connect())



    monkeypatch.setattr(
        type(keyword_store),
        "_connect",
        lambda self: failing_connect(),
    )

    with pytest.raises(
        sqlite3.OperationalError,
        match="Simulated generation insertion failure",
    ):
        keyword_store.stage_generation(
            session_id,
            generation_id,
            [
                make_document(
                    "First Python document",
                    "first-1",
                    "file-1",
                ),
                make_document(
                    "Second Java document",
                    "second-1",
                    "file-2",
                ),
            ],
        )

    monkeypatch.setattr(
        type(keyword_store),
        "_connect",
        lambda self: failing_connect(),
    )

    results = keyword_store.get_all_documents(
        session_id,
        generation_id=generation_id,
    )

    assert results == []
