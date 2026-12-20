"""Tests for session-isolated FAISS vector storage and retrieval."""

import hashlib
import json
from uuid import uuid4

import faiss

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.retriever import (
    SessionKeywordStore,
    SessionVectorStore,
    reciprocal_rank_fusion,
)


class FakeEmbeddings(Embeddings):
    """Generate deterministic embeddings without downloading a model."""

    # pylint: disable=too-few-public-methods

    def __init__(self, **kwargs):
        """Accept the same configuration arguments as Hugging Face embeddings."""
        del kwargs

    @staticmethod
    def _embed(text):
        """Convert text into a deterministic numeric vector."""
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [value / 255.0 for value in digest[:8]]

    def embed_documents(self, texts):
        """Generate embeddings for multiple documents."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        """Generate an embedding for a search query."""
        return self._embed(text)


@pytest.fixture(name="vector_store")
def create_vector_store(tmp_path, monkeypatch):
    """Create a real FAISS store with mocked Hugging Face embeddings."""
    monkeypatch.setattr(
        "backend.retriever.HuggingFaceEmbeddings",
        FakeEmbeddings,
    )

    store = SessionVectorStore(storage_dir=str(tmp_path / "vectors"))
    yield store
    store.close()


def make_document(
    content,
    document_id,
    file_document_id,
):
    """Create a document with the metadata required by the vector store."""
    return Document(
        page_content=content,
        metadata={
            "document_id": document_id,
            "file_document_id": file_document_id,
        },
    )


def test_add_documents_creates_session_index(vector_store):
    """Create a native FAISS index and persist document metadata."""

    session_id = str(uuid4())
    documents = [
        make_document("Python programming language", "chunk-1", "file-1"),
    ]

    vector_store.add_documents(session_id, documents)

    session_dir = vector_store.storage_dir / session_id
    metadata_path = session_dir / "documents.json"

    assert (session_dir / "index.faiss").exists()
    assert metadata_path.exists()
    assert not (session_dir / "index.pkl").exists()

    index = faiss.read_index(str(session_dir / "index.faiss"))
    assert isinstance(index, faiss.IndexIDMap2)
    assert index.ntotal == 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert len(metadata["documents"]) == 1

    stored_document = next(iter(metadata["documents"].values()))
    assert stored_document["document_id"] == "chunk-1"
    assert stored_document["page_content"] == "Python programming language"
    assert stored_document["metadata"]["file_document_id"] == "file-1"
    assert stored_document["metadata"]["session_id"] == session_id

    assert documents[0].metadata["session_id"] == session_id


def test_sessions_have_isolated_vector_indexes(vector_store):
    """Keep documents from different sessions isolated."""
    first_session = str(uuid4())
    second_session = str(uuid4())

    vector_store.add_documents(
        first_session,
        [make_document("Python programming", "first-1", "first-file")],
    )
    vector_store.add_documents(
        second_session,
        [make_document("Java programming", "second-1", "second-file")],
    )

    first_results = vector_store.similarity_search(
        first_session,
        "Python programming",
    )
    second_results = vector_store.similarity_search(
        second_session,
        "Java programming",
    )

    assert first_results
    assert second_results
    assert all(
        item.metadata["session_id"] == first_session
        for item in first_results
    )
    assert all(
        item.metadata["session_id"] == second_session
        for item in second_results
    )


def test_similarity_search_returns_empty_for_missing_session(vector_store):
    """Return no results when a session has no persisted index."""
    assert vector_store.similarity_search(str(uuid4()), "Python") == []


def test_similarity_search_rejects_invalid_k(vector_store):
    """Reject a non-positive retrieval limit."""
    session_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [make_document("Python programming", "chunk-1", "file-1")],
    )

    with pytest.raises(ValueError, match="positive integer"):
        vector_store.similarity_search(session_id, "Python", k=0)


def test_similarity_search_reloads_persisted_index(
    tmp_path,
    monkeypatch,
):
    """Load a session's FAISS index after creating a new store instance."""
    monkeypatch.setattr(
        "backend.retriever.HuggingFaceEmbeddings",
        FakeEmbeddings,
    )
    storage_dir = tmp_path / "vectors"
    session_id = str(uuid4())

    first_store = SessionVectorStore(storage_dir=str(storage_dir))
    first_store.add_documents(
        session_id,
        [make_document("Python programming", "chunk-1", "file-1")],
    )
    first_store.close()

    second_store = SessionVectorStore(storage_dir=str(storage_dir))

    try:
        results = second_store.similarity_search(session_id, "Python")

        assert len(results) == 1
        assert results[0].metadata["session_id"] == session_id
        assert results[0].metadata["document_id"] == "chunk-1"
    finally:
        second_store.close()

def test_get_all_documents_returns_every_session_chunk(vector_store):
    """Return all stored chunks, even when normal retrieval uses top-k."""
    session_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [
            make_document("Python programming", "chunk-1", "file-1"),
            make_document("LangGraph framework", "chunk-2", "file-1"),
            make_document("Groq API integration", "chunk-3", "file-1"),
            make_document("FAISS vector search", "chunk-4", "file-1"),
            make_document("Neo4j graph database", "chunk-5", "file-1"),
        ],
    )

    results = vector_store.get_all_documents(session_id)

    assert len(results) == 5
    assert {
        document.metadata["document_id"]
        for document in results
    } == {
        "chunk-1",
        "chunk-2",
        "chunk-3",
        "chunk-4",
        "chunk-5",
    }
    assert all(
        document.metadata["session_id"] == session_id
        for document in results
    )


def test_get_all_documents_preserves_content_and_metadata(vector_store):
    """Preserve original chunk text and provenance metadata."""
    session_id = str(uuid4())
    document = make_document(
        "LangGraph uses Python.",
        "chunk-1",
        "file-1",
    )

    vector_store.add_documents(session_id, [document])

    results = vector_store.get_all_documents(session_id)

    assert len(results) == 1
    assert results[0].page_content == "LangGraph uses Python."
    assert results[0].metadata["document_id"] == "chunk-1"
    assert results[0].metadata["file_document_id"] == "file-1"
    assert results[0].metadata["session_id"] == session_id


def test_get_all_documents_returns_only_requested_session(vector_store):
    """Never return chunks belonging to another session."""
    first_session = str(uuid4())
    second_session = str(uuid4())

    vector_store.add_documents(
        first_session,
        [make_document("Python project", "chunk-1", "file-1")],
    )
    vector_store.add_documents(
        second_session,
        [make_document("Java project", "chunk-2", "file-2")],
    )

    results = vector_store.get_all_documents(first_session)

    assert len(results) == 1
    assert results[0].page_content == "Python project"
    assert results[0].metadata["session_id"] == first_session

def test_delete_document_removes_only_matching_file_chunks(vector_store):
    """Remove one uploaded file without deleting other file chunks."""
    session_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [
            make_document("Python introduction", "chunk-1", "file-1"),
            make_document("Python functions", "chunk-2", "file-1"),
            make_document("Java introduction", "chunk-3", "file-2"),
        ],
    )

    deleted_count = vector_store.delete_document(
        session_id,
        "file-1",
    )

    remaining = vector_store.similarity_search(
        session_id,
        "Java introduction",
        k=5,
    )

    assert deleted_count == 2
    assert len(remaining) == 1
    assert remaining[0].metadata["file_document_id"] == "file-2"


def test_delete_document_returns_zero_for_missing_file(vector_store):
    """Return zero when the requested file has no indexed chunks."""
    session_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [make_document("Python introduction", "chunk-1", "file-1")],
    )

    assert vector_store.delete_document(session_id, "missing-file") == 0


def test_delete_document_rejects_invalid_file_id(vector_store):
    """Reject an empty file identifier."""
    with pytest.raises(ValueError, match="non-empty string"):
        vector_store.delete_document(str(uuid4()), "")


def test_delete_session_removes_only_requested_session(
    vector_store,
):
    """Delete one session's index while preserving another session."""
    first_session = str(uuid4())
    second_session = str(uuid4())

    vector_store.add_documents(
        first_session,
        [make_document("Python programming", "first-1", "first-file")],
    )
    vector_store.add_documents(
        second_session,
        [make_document("Java programming", "second-1", "second-file")],
    )

    vector_store.delete_session(first_session)

    first_results = vector_store.similarity_search(
        first_session,
        "Python",
    )
    second_results = vector_store.similarity_search(
        second_session,
        "Java",
    )

    assert first_results == []
    assert len(second_results) == 1
    assert second_results[0].metadata["session_id"] == second_session
    assert not (vector_store.storage_dir / first_session).exists()
    assert (vector_store.storage_dir / second_session).exists()


def test_delete_session_rejects_invalid_session_id(vector_store):
    """Reject invalid session IDs before accessing storage."""
    with pytest.raises(ValueError, match="Invalid session ID"):
        vector_store.delete_session("invalid-session")


def test_add_documents_rejects_invalid_session_id(vector_store):
    """Reject invalid session IDs before indexing documents."""
    documents = [
        make_document("Python programming", "chunk-1", "file-1"),
    ]

    with pytest.raises(ValueError, match="Invalid session ID"):
        vector_store.add_documents("invalid-session", documents)


def test_close_is_idempotent(vector_store):
    """Allow the store to be closed more than once."""
    vector_store.close()
    vector_store.close()

    assert vector_store.embeddings is None


def test_operations_fail_after_close(vector_store):
    """Prevent vector operations after the store has been closed."""
    session_id = str(uuid4())
    documents = [
        make_document("Python programming", "chunk-1", "file-1"),
    ]

    vector_store.close()

    with pytest.raises(RuntimeError, match="closed"):
        vector_store.add_documents(session_id, documents)

    with pytest.raises(RuntimeError, match="closed"):
        vector_store.similarity_search(session_id, "Python")

    with pytest.raises(RuntimeError, match="closed"):
        vector_store.delete_session(session_id)

    with pytest.raises(RuntimeError, match="closed"):
        vector_store.delete_document(session_id, "file-1")


@pytest.fixture(name="keyword_store")
def create_keyword_store(tmp_path):
    """Create a temporary SQLite FTS5 keyword store."""
    store = SessionKeywordStore(
        database_path=str(tmp_path / "keyword-index.sqlite3")
    )
    yield store
    store.close()


def test_keyword_store_indexes_and_searches_documents(keyword_store):
    """Find chunks using keyword matching."""
    session_id = str(uuid4())

    keyword_store.add_documents(
        session_id,
        [
            make_document(
                "Python supports object oriented programming",
                "chunk-1",
                "file-1",
            ),
            make_document(
                "Java supports enterprise applications",
                "chunk-2",
                "file-2",
            ),
        ],
    )

    results = keyword_store.keyword_search(
        session_id,
        "Python object oriented",
    )

    assert len(results) == 1
    assert results[0].metadata["document_id"] == "chunk-1"
    assert results[0].metadata["session_id"] == session_id


def test_keyword_search_is_session_isolated(keyword_store):
    """Never return keyword results belonging to another session."""
    first_session = str(uuid4())
    second_session = str(uuid4())

    keyword_store.add_documents(
        first_session,
        [make_document("Python programming language", "first-1", "file-1")],
    )
    keyword_store.add_documents(
        second_session,
        [make_document("Python programming language", "second-1", "file-2")],
    )

    first_results = keyword_store.keyword_search(
        first_session,
        "Python",
    )
    second_results = keyword_store.keyword_search(
        second_session,
        "Python",
    )

    assert len(first_results) == 1
    assert len(second_results) == 1
    assert first_results[0].metadata["document_id"] == "first-1"
    assert second_results[0].metadata["document_id"] == "second-1"


def test_keyword_search_returns_empty_for_missing_session(keyword_store):
    """Return no results when the session has no indexed chunks."""
    assert keyword_store.keyword_search(str(uuid4()), "Python") == []


def test_keyword_search_returns_empty_for_empty_query(keyword_store):
    """Handle empty and whitespace-only queries safely."""
    session_id = str(uuid4())

    assert keyword_store.keyword_search(session_id, "") == []
    assert keyword_store.keyword_search(session_id, "   ") == []
    assert keyword_store.keyword_search(session_id, "!!!") == []


def test_keyword_search_rejects_invalid_k(keyword_store):
    """Reject non-positive keyword retrieval limits."""
    with pytest.raises(ValueError, match="positive integer"):
        keyword_store.keyword_search(str(uuid4()), "Python", k=0)


def test_keyword_store_reloads_persisted_index(tmp_path):
    """Retrieve keyword chunks after reopening the SQLite database."""
    database_path = str(tmp_path / "keyword-index.sqlite3")
    session_id = str(uuid4())

    first_store = SessionKeywordStore(database_path)
    first_store.add_documents(
        session_id,
        [make_document("Python programming language", "chunk-1", "file-1")],
    )
    first_store.close()

    second_store = SessionKeywordStore(database_path)

    try:
        results = second_store.keyword_search(session_id, "Python")

        assert len(results) == 1
        assert results[0].metadata["document_id"] == "chunk-1"
        assert results[0].metadata["session_id"] == session_id
    finally:
        second_store.close()


def test_keyword_store_updates_existing_document(keyword_store):
    """Replace an existing chunk instead of creating duplicate records."""
    session_id = str(uuid4())

    keyword_store.add_documents(
        session_id,
        [make_document("Python programming", "chunk-1", "file-1")],
    )
    keyword_store.add_documents(
        session_id,
        [make_document("Java programming", "chunk-1", "file-1")],
    )

    python_results = keyword_store.keyword_search(session_id, "Python")
    java_results = keyword_store.keyword_search(session_id, "Java")

    assert python_results == []
    assert len(java_results) == 1


def test_keyword_delete_document_removes_only_matching_file(keyword_store):
    """Delete one file's chunks without affecting other files or sessions."""
    first_session = str(uuid4())
    second_session = str(uuid4())

    keyword_store.add_documents(
        first_session,
        [
            make_document("Python introduction", "chunk-1", "file-1"),
            make_document("Python functions", "chunk-2", "file-1"),
            make_document("Python classes", "chunk-3", "file-2"),
        ],
    )
    keyword_store.add_documents(
        second_session,
        [make_document("Python introduction", "chunk-4", "file-1")],
    )

    deleted_count = keyword_store.delete_document(
        first_session,
        "file-1",
    )

    first_results = keyword_store.keyword_search(first_session, "Python")
    second_results = keyword_store.keyword_search(second_session, "Python")

    assert deleted_count == 2
    assert len(first_results) == 1
    assert first_results[0].metadata["file_document_id"] == "file-2"
    assert len(second_results) == 1


def test_keyword_delete_session_preserves_other_sessions(keyword_store):
    """Delete one session's keyword records only."""
    first_session = str(uuid4())
    second_session = str(uuid4())

    keyword_store.add_documents(
        first_session,
        [make_document("Python programming", "first-1", "first-file")],
    )
    keyword_store.add_documents(
        second_session,
        [make_document("Java programming", "second-1", "second-file")],
    )

    keyword_store.delete_session(first_session)

    first_results = keyword_store.keyword_search(first_session, "Python")
    second_results = keyword_store.keyword_search(second_session, "Java")

    assert first_results == []
    assert len(second_results) == 1


def test_keyword_store_rejects_invalid_session_id(keyword_store):
    """Reject invalid session IDs before accessing SQLite."""
    with pytest.raises(ValueError, match="Invalid session ID"):
        keyword_store.keyword_search("invalid-session", "Python")

    with pytest.raises(ValueError, match="Invalid session ID"):
        keyword_store.add_documents(
            "invalid-session",
            [make_document("Python", "chunk-1", "file-1")],
        )


def test_keyword_store_operations_fail_after_close(tmp_path):
    """Prevent keyword operations after closing the store."""
    store = SessionKeywordStore(
        str(tmp_path / "keyword-index.sqlite3")
    )
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.keyword_search(str(uuid4()), "Python")

    with pytest.raises(RuntimeError, match="closed"):
        store.delete_session(str(uuid4()))


def test_reciprocal_rank_fusion_combines_and_deduplicates_results():
    """Combine both ranked lists and retain duplicate chunks only once."""
    vector_results = [
        make_document("Python introduction", "chunk-1", "file-1"),
        make_document("Python functions", "chunk-2", "file-1"),
    ]
    keyword_results = [
        make_document("Python functions", "chunk-2", "file-1"),
        make_document("Python classes", "chunk-3", "file-2"),
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    assert len(results) == 3
    assert results[0].metadata["document_id"] == "chunk-2"
    assert {
        document.metadata["document_id"]
        for document in results
    } == {"chunk-1", "chunk-2", "chunk-3"}


def test_reciprocal_rank_fusion_respects_result_limit():
    """Return no more than the requested number of fused chunks."""
    vector_results = [
        make_document("Python", "chunk-1", "file-1"),
        make_document("Java", "chunk-2", "file-2"),
    ]
    keyword_results = [
        make_document("Java", "chunk-2", "file-2"),
        make_document("Rust", "chunk-3", "file-3"),
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
        limit=2,
    )

    assert len(results) == 2
    assert results[0].metadata["document_id"] == "chunk-2"


def test_reciprocal_rank_fusion_handles_empty_results():
    """Support either retrieval method returning no results."""
    document = make_document("Python", "chunk-1", "file-1")

    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([document], []) == [document]
    assert reciprocal_rank_fusion([], [document]) == [document]


def test_reciprocal_rank_fusion_rejects_invalid_parameters():
    """Reject invalid RRF constants and result limits."""
    with pytest.raises(ValueError, match="RRF k"):
        reciprocal_rank_fusion([], [], k=0)

    with pytest.raises(ValueError, match="limit"):
        reciprocal_rank_fusion([], [], limit=0)

def test_native_index_preserves_document_metadata_after_reload(
    tmp_path,
    monkeypatch,
):
    """Restore native FAISS documents and metadata after reopening."""


    monkeypatch.setattr(
        "backend.retriever.HuggingFaceEmbeddings",
        FakeEmbeddings,
    )
    storage_dir = tmp_path / "vectors"
    session_id = str(uuid4())

    first_store = SessionVectorStore(storage_dir=str(storage_dir))

    try:
        first_store.add_documents(
            session_id,
            [
                Document(
                    page_content="Python programming language",
                    metadata={
                        "document_id": "chunk-1",
                        "file_document_id": "file-1",
                        "filename": "python.txt",
                        "page_number": 3,
                    },
                ),
            ],
        )

        session_dir = storage_dir / session_id
        metadata_path = session_dir / "documents.json"

        assert metadata_path.exists()
        assert not (session_dir / "index.pkl").exists()

        native_index = faiss.read_index(
            str(session_dir / "index.faiss")
        )
        assert isinstance(native_index, faiss.IndexIDMap2)
        assert native_index.ntotal == 1

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        assert metadata["schema_version"] == 1
    finally:
        first_store.close()

    second_store = SessionVectorStore(storage_dir=str(storage_dir))

    try:
        results = second_store.similarity_search(
            session_id,
            "Python programming language",
        )

        assert len(results) == 1
        assert results[0].page_content == "Python programming language"
        assert results[0].metadata == {
            "document_id": "chunk-1",
            "file_document_id": "file-1",
            "filename": "python.txt",
            "page_number": 3,
            "session_id": session_id,
        }
    finally:
        second_store.close()

def test_native_index_persists_incremental_document_additions(vector_store):
    """Persist new documents without losing existing native FAISS records."""


    session_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [
            make_document("Python programming language", "chunk-1", "file-1"),
        ],
    )
    vector_store.add_documents(
        session_id,
        [
            make_document("Java enterprise applications", "chunk-2", "file-2"),
        ],
    )

    session_dir = vector_store.storage_dir / session_id
    index = faiss.read_index(str(session_dir / "index.faiss"))
    metadata = json.loads(
        (session_dir / "documents.json").read_text(encoding="utf-8")
    )

    assert isinstance(index, faiss.IndexIDMap2)
    assert index.ntotal == 2
    assert len(metadata["documents"]) == 2

    results = vector_store.similarity_search(
        session_id,
        "Java enterprise applications",
        k=2,
    )

    assert {item.metadata["document_id"] for item in results} == {
        "chunk-1",
        "chunk-2",
    }

def test_native_index_deletes_only_matching_file_chunks(vector_store):
    """Remove matching vectors and metadata from the native index."""


    session_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [
            make_document("Python introduction", "chunk-1", "file-1"),
            make_document("Python functions", "chunk-2", "file-1"),
            make_document("Java introduction", "chunk-3", "file-2"),
        ],
    )

    deleted_count = vector_store.delete_document(session_id, "file-1")

    session_dir = vector_store.storage_dir / session_id
    index = faiss.read_index(str(session_dir / "index.faiss"))
    metadata = json.loads(
        (session_dir / "documents.json").read_text(encoding="utf-8")
    )

    assert deleted_count == 2
    assert index.ntotal == 1
    assert len(metadata["documents"]) == 1

    remaining = list(metadata["documents"].values())
    assert remaining[0]["document_id"] == "chunk-3"
    assert remaining[0]["metadata"]["file_document_id"] == "file-2"

    results = vector_store.similarity_search(session_id, "Java", k=5)
    assert len(results) == 1
    assert results[0].metadata["document_id"] == "chunk-3"
