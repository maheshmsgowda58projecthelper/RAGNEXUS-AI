
"""Tests for generation-based session-isolated FAISS storage."""

# Pytest fixture parameters intentionally reuse fixture function names.
# pylint: disable=redefined-outer-name

from uuid import uuid4

import faiss
import pytest
from langchain_core.documents import Document

from backend.retriever import SessionVectorStore


class FakeEmbeddings:
    """Provide deterministic embeddings for isolated unit tests."""

    def __init__(self, *args, **kwargs):
        """Initialize the fake embedding model."""
        del args, kwargs

    @staticmethod
    def _embed(text):
        """Create a deterministic vector from input text."""
        text = text.lower()

        return [
            float(text.count("python") + 1),
            float(text.count("java") + 1),
            float(text.count("document") + 1),
            float(len(text) % 10 + 1),
        ]

    def embed_documents(self, texts):
        """Embed multiple documents."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        """Embed a search query."""
        return self._embed(text)


def make_document(content, document_id, file_document_id):
    """Create a document with required retrieval metadata."""
    return Document(
        page_content=content,
        metadata={
            "document_id": document_id,
            "file_document_id": file_document_id,
        },
    )


@pytest.fixture
def vector_store(tmp_path, monkeypatch):
    """Create an isolated vector store with fake embeddings."""
    monkeypatch.setattr(
        "backend.retriever.HuggingFaceEmbeddings",
        FakeEmbeddings,
    )

    store = SessionVectorStore(
        storage_dir=str(tmp_path / "vectors"),
    )

    yield store

    store.close()


def test_stage_generation_creates_separate_native_index(vector_store):
    """Stage a generation without modifying the legacy session index."""
    session_id = str(uuid4())
    generation_id = str(uuid4())

    vector_store.add_documents(
        session_id,
        [
            make_document(
                "Legacy Python document",
                "legacy-1",
                "legacy-file",
            ),
        ],
    )

    staged_count = vector_store.stage_generation(
        session_id,
        generation_id,
        [
            make_document(
                "New generation document",
                "generation-1",
                "new-file",
            ),
            make_document(
                "Another new generation document",
                "generation-2",
                "new-file",
            ),
        ],
    )

    generation_dir = (
        vector_store.storage_dir
        / session_id
        / "generations"
        / generation_id
    )

    assert staged_count == 2
    assert (generation_dir / "index.faiss").exists()
    assert (generation_dir / "documents.json").exists()

    generation_index = faiss.read_index(
        str(generation_dir / "index.faiss")
    )

    assert isinstance(generation_index, faiss.IndexIDMap2)
    assert generation_index.ntotal == 2

    legacy_documents = vector_store.get_all_documents(session_id)

    assert len(legacy_documents) == 1
    assert legacy_documents[0].metadata["document_id"] == "legacy-1"


def test_generations_are_isolated_within_same_session(vector_store):
    """Keep multiple generations independent within one session."""
    session_id = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    vector_store.stage_generation(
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

    vector_store.stage_generation(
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

    first_results = vector_store.get_all_documents(
        session_id,
        generation_id=first_generation,
    )

    second_results = vector_store.get_all_documents(
        session_id,
        generation_id=second_generation,
    )

    assert len(first_results) == 1
    assert len(second_results) == 1

    assert first_results[0].metadata["document_id"] == "first-1"
    assert second_results[0].metadata["document_id"] == "second-1"


def test_similarity_search_uses_requested_generation(vector_store):
    """Search only the generation explicitly requested."""
    session_id = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    vector_store.stage_generation(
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

    vector_store.stage_generation(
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

    first_results = vector_store.similarity_search(
        session_id,
        "Python programming language",
        k=5,
        generation_id=first_generation,
    )

    second_results = vector_store.similarity_search(
        session_id,
        "Java enterprise application",
        k=5,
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


def test_generation_reloads_after_reopening_store(
    tmp_path,
    monkeypatch,
):
    """Load a staged generation from disk using a new store instance."""
    monkeypatch.setattr(
        "backend.retriever.HuggingFaceEmbeddings",
        FakeEmbeddings,
    )

    storage_dir = tmp_path / "vectors"
    session_id = str(uuid4())
    generation_id = str(uuid4())

    first_store = SessionVectorStore(
        storage_dir=str(storage_dir)
    )

    first_store.stage_generation(
        session_id,
        generation_id,
        [
            make_document(
                "Persistent generation document",
                "generation-1",
                "generation-file",
            ),
        ],
    )

    first_store.close()

    second_store = SessionVectorStore(
        storage_dir=str(storage_dir)
    )

    try:
        results = second_store.similarity_search(
            session_id,
            "Persistent generation document",
            generation_id=generation_id,
        )

        assert len(results) == 1
        assert results[0].page_content == (
            "Persistent generation document"
        )
        assert results[0].metadata["document_id"] == "generation-1"
        assert results[0].metadata["session_id"] == session_id

        all_documents = second_store.get_all_documents(
            session_id,
            generation_id=generation_id,
        )

        assert len(all_documents) == 1
    finally:
        second_store.close()


def test_delete_generation_preserves_other_generations(vector_store):
    """Delete one generation without affecting another generation."""
    session_id = str(uuid4())
    first_generation = str(uuid4())
    second_generation = str(uuid4())

    vector_store.stage_generation(
        session_id,
        first_generation,
        [
            make_document(
                "First generation document",
                "first-1",
                "first-file",
            ),
        ],
    )

    vector_store.stage_generation(
        session_id,
        second_generation,
        [
            make_document(
                "Second generation document",
                "second-1",
                "second-file",
            ),
        ],
    )

    vector_store.delete_generation(
        session_id,
        first_generation,
    )

    first_results = vector_store.get_all_documents(
        session_id,
        generation_id=first_generation,
    )

    second_results = vector_store.get_all_documents(
        session_id,
        generation_id=second_generation,
    )

    first_generation_dir = (
        vector_store.storage_dir
        / session_id
        / "generations"
        / first_generation
    )

    second_generation_dir = (
        vector_store.storage_dir
        / session_id
        / "generations"
        / second_generation
    )

    assert first_results == []
    assert len(second_results) == 1

    assert not first_generation_dir.exists()
    assert second_generation_dir.exists()


def test_failed_generation_staging_preserves_existing_generation(
    vector_store,
    monkeypatch,
):
    """Preserve an existing generation when another generation fails."""
    session_id = str(uuid4())
    existing_generation = str(uuid4())
    failed_generation = str(uuid4())

    vector_store.stage_generation(
        session_id,
        existing_generation,
        [
            make_document(
                "Existing valid generation",
                "existing-1",
                "existing-file",
            ),
        ],
    )

    def fail_persistence(**kwargs):
        """Simulate a failure while publishing a staged generation."""
        del kwargs
        raise OSError("Simulated generation persistence failure")

    monkeypatch.setattr(
        vector_store.persistence,
        "persist_generation",
        fail_persistence,
    )

    with pytest.raises(
        OSError,
        match="Simulated generation persistence failure",
    ):
        vector_store.stage_generation(
            session_id,
            failed_generation,
            [
                make_document(
                    "Generation that fails",
                    "failed-1",
                    "failed-file",
                ),
            ],
        )

    existing_results = vector_store.get_all_documents(
        session_id,
        generation_id=existing_generation,
    )

    failed_results = vector_store.get_all_documents(
        session_id,
        generation_id=failed_generation,
    )

    assert len(existing_results) == 1
    assert existing_results[0].metadata["document_id"] == "existing-1"
    assert failed_results == []


def test_stage_generation_rejects_empty_documents(vector_store):
    """Reject an empty generation without creating a persisted index."""
    session_id = str(uuid4())
    generation_id = str(uuid4())

    with pytest.raises(
        ValueError,
        match="without document chunks",
    ):
        vector_store.stage_generation(
            session_id,
            generation_id,
            [],
        )


def test_stage_generation_rejects_invalid_generation_id(vector_store):
    """Reject an invalid generation identifier."""
    with pytest.raises(
        ValueError,
        match="Invalid generation ID",
    ):
        vector_store.stage_generation(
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
