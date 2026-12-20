
"""Tests for session-isolated, generation-based document ingestion."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from backend.ingestion import DocumentIngestion

SESSION_ID = str(uuid4())


class FakeVectorStore:
    """Capture staged vector generations without deleting active data."""

    # pylint: disable=too-few-public-methods

    def __init__(self):
        """Initialize generation storage."""
        self.generations = {}
        self.deleted_generations = []

    def stage_generation(self, session_id, generation_id, documents):
        """Stage documents under a new generation."""
        key = (session_id, generation_id)

        if key in self.generations:
            raise ValueError("Generation already exists.")

        self.generations[key] = list(documents)
        return len(documents)

    def get_all_documents(self, session_id, generation_id=None):
        """Return documents belonging to a generation."""
        return list(self.generations.get((session_id, generation_id), []))

    def delete_generation(self, session_id, generation_id):
        """Delete only the requested staged generation."""
        key = (session_id, generation_id)
        documents = self.generations.pop(key, [])
        self.deleted_generations.append(key)
        return len(documents)

    def get_generation_ids(self, session_id):
        """Return all generations belonging to a session."""
        return [
            generation_id
            for stored_session, generation_id in self.generations
            if stored_session == session_id
        ]


class FakeKeywordStore:
    """Capture staged keyword generations without deleting active data."""

    # pylint: disable=too-few-public-methods

    def __init__(self, fail_add=False):
        """Initialize keyword generation storage."""
        self.generations = {}
        self.deleted_generations = []
        self.fail_add = fail_add

    def stage_generation(self, session_id, generation_id, documents):
        """Stage documents or simulate a keyword-indexing failure."""
        if self.fail_add:
            raise RuntimeError("keyword indexing failed")

        key = (session_id, generation_id)

        if key in self.generations:
            raise ValueError("Generation already exists.")

        self.generations[key] = list(documents)
        return len(documents)

    def get_all_documents(self, session_id, generation_id=None):
        """Return documents belonging to a generation."""
        return list(self.generations.get((session_id, generation_id), []))

    def delete_generation(self, session_id, generation_id):
        """Delete only the requested staged generation."""
        key = (session_id, generation_id)
        documents = self.generations.pop(key, [])
        self.deleted_generations.append(key)
        return len(documents)

    def get_generation_ids(self, session_id):
        """Return all generations belonging to a session."""
        return [
            generation_id
            for stored_session, generation_id in self.generations
            if stored_session == session_id
        ]


class FakeGraphStore:
    """Capture graph operations to verify ingestion does not use Neo4j."""

    # pylint: disable=too-few-public-methods

    def __init__(self):
        """Initialize captured graph records."""
        self.documents = []
        self.entities = []
        self.links = []
        self.relationships = []
        self.deleted_sessions = []

    def delete_session(self, session_id):
        """Capture graph deletion."""
        self.deleted_sessions.append(session_id)

    def add_document(self, **kwargs):
        """Capture a graph document."""
        self.documents.append(kwargs)
        return kwargs

    def add_entity(self, **kwargs):
        """Capture a graph entity."""
        self.entities.append(kwargs)
        return kwargs

    def link_document_to_entity(self, **kwargs):
        """Capture a document-to-entity link."""
        self.links.append(kwargs)
        return True

    def add_relationship(self, **kwargs):
        """Capture a graph relationship."""
        self.relationships.append(kwargs)
        return True


class FakePersistentSemanticCache:
    """Simulate persistent corpus activation through Redis."""

    # pylint: disable=too-few-public-methods

    def __init__(self):
        """Initialize persistent activation state."""
        self.versions = {}
        self.generations = {}
        self.activations = []
        self.fail_activation = False

    def get_corpus_version(self, session_id):
        """Return the persisted corpus version."""
        return self.versions.get(session_id, "0")

    def activate_corpus_generation(self, session_id, generation_id):
        """Persist a generation and advance its corpus version."""
        if self.fail_activation:
            raise RuntimeError("persistent activation failed")

        version = int(self.get_corpus_version(session_id)) + 1

        self.versions[session_id] = str(version)
        self.generations[session_id] = generation_id
        self.activations.append((session_id, generation_id))

        return str(version)


class FakeSemanticCache:
    """Capture corpus-cache invalidation and version changes."""

    # pylint: disable=too-few-public-methods

    def __init__(self):
        """Initialize cache version state."""
        self.invalidated_sessions = []
        self.versions = {}

    def get_corpus_version(self, session_id):
        """Return the current corpus version."""
        return self.versions.get(session_id, "0")

    def invalidate_session_corpus(self, session_id):
        """Invalidate the session cache and advance its version."""
        self.invalidated_sessions.append(session_id)
        version = int(self.get_corpus_version(session_id)) + 1
        self.versions[session_id] = str(version)
        return 0


def make_ingestion(vector=None, graph=None, cache=None, keyword=None):
    """Build ingestion with deterministic test dependencies."""
    vector = vector if vector is not None else FakeVectorStore()
    graph = graph if graph is not None else FakeGraphStore()

    options = {}

    if cache is not None:
        options["semantic_cache"] = cache

    if keyword is not None:
        options["keyword_store"] = keyword

    ingestion = DocumentIngestion(
        vector,
        graph,
        chunk_size=500,
        chunk_overlap=50,
        **options,
    )

    return ingestion, vector, graph


def assert_graph_untouched(graph):
    """Verify that ingestion performs no Neo4j operations."""
    assert not graph.documents
    assert not graph.entities
    assert not graph.links
    assert not graph.relationships
    assert not graph.deleted_sessions


def active_generation(ingestion, session_id=SESSION_ID):
    """Return the coordinator's active corpus snapshot."""
    return ingestion.corpus_coordinator.snapshot(session_id)


def test_ingestion_initialization():
    """Initialize ingestion with configured chunk settings."""
    ingestion, _, _ = make_ingestion()

    assert ingestion.chunk_size == 500
    assert ingestion.chunk_overlap == 50


def test_ingestion_does_not_require_llm():
    """Initialize ingestion without storing or requiring a language model."""
    ingestion, _, graph = make_ingestion()

    assert not hasattr(ingestion, "llm")
    assert_graph_untouched(graph)


@pytest.mark.parametrize("chunk_size", [True, 500.5, "500", None])
def test_ingestion_rejects_non_integer_chunk_size(chunk_size):
    """Reject chunk sizes that are not integers."""
    with pytest.raises(ValueError, match="chunk_size must be an integer"):
        DocumentIngestion(
            FakeVectorStore(),
            FakeGraphStore(),
            chunk_size=chunk_size,
            chunk_overlap=0,
        )


@pytest.mark.parametrize("chunk_overlap", [True, 50.5, "50", None])
def test_ingestion_rejects_non_integer_overlap(chunk_overlap):
    """Reject overlap values that are not integers."""
    with pytest.raises(
        ValueError,
        match="chunk_overlap must be an integer",
    ):
        DocumentIngestion(
            FakeVectorStore(),
            FakeGraphStore(),
            chunk_size=500,
            chunk_overlap=chunk_overlap,
        )


def test_ingestion_rejects_invalid_chunk_size():
    """Reject a chunk size below the supported minimum."""
    with pytest.raises(ValueError, match="chunk_size"):
        DocumentIngestion(
            FakeVectorStore(),
            FakeGraphStore(),
            chunk_size=50,
            chunk_overlap=0,
        )


def test_ingestion_rejects_invalid_overlap():
    """Reject an overlap equal to the chunk size."""
    with pytest.raises(ValueError, match="chunk_overlap"):
        DocumentIngestion(
            FakeVectorStore(),
            FakeGraphStore(),
            chunk_size=100,
            chunk_overlap=100,
        )


def test_load_text_file(tmp_path):
    """Load a text file and verify its content and metadata."""
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    documents = DocumentIngestion.load_file(file_path)

    assert len(documents) == 1
    assert "Python" in documents[0].page_content
    assert documents[0].metadata["filename"] == "sample.txt"
    assert documents[0].metadata["source"] == str(file_path)


def test_load_markdown_file(tmp_path):
    """Load a Markdown file and verify its content."""
    file_path = tmp_path / "sample.md"
    file_path.write_text(
        "# Python\n\nA programming language.",
        encoding="utf-8",
    )

    documents = DocumentIngestion.load_file(file_path)

    assert len(documents) == 1
    assert "Python" in documents[0].page_content


def test_load_pdf_file_preserves_page_metadata(tmp_path, monkeypatch):
    """Load PDF pages and preserve their zero-based page numbers."""

    class FakePage:
        """Represent a PDF page."""

        def __init__(self, content):
            self.content = content

        def extract_text(self):
            """Return the simulated page content."""
            return self.content

        def get_text_length(self):
            """Return the simulated page content length."""
            return len(self.content)

    def fake_pdf_reader(_path):
        """Return a simulated PDF reader with two pages."""
        return SimpleNamespace(
            pages=[
                FakePage("Python programming language."),
                FakePage("Java enterprise applications."),
            ]
        )

    monkeypatch.setattr(
        "backend.ingestion.PdfReader",
        fake_pdf_reader,
        raising=False,
    )

    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"fake PDF")

    documents = DocumentIngestion.load_file(file_path)

    assert len(documents) == 2
    assert documents[0].page_content == "Python programming language."
    assert documents[1].page_content == "Java enterprise applications."
    assert documents[0].metadata["page"] == 0
    assert documents[1].metadata["page"] == 1
    assert all(
        document.metadata["filename"] == "sample.pdf"
        for document in documents
    )


def test_load_text_file_supports_non_utf8_encoding(tmp_path):
    """Load a text file when its content is not UTF-8 encoded."""
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes("Café programming".encode("cp1252"))

    documents = DocumentIngestion.load_file(file_path)

    assert len(documents) == 1
    assert documents[0].page_content == "Café programming"


def test_load_file_not_found(tmp_path):
    """Raise an error when the requested file does not exist."""
    with pytest.raises(FileNotFoundError):
        DocumentIngestion.load_file(tmp_path / "missing.txt")


def test_load_file_rejects_unsupported_extension(tmp_path):
    """Reject files with unsupported extensions."""
    file_path = tmp_path / "sample.csv"
    file_path.write_text("a,b,c", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        DocumentIngestion.load_file(file_path)


def test_ingest_text_file_stages_vectors_without_graph(tmp_path):
    """Stage a text file without calling Groq or Neo4j."""
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language created by Guido van Rossum.",
        encoding="utf-8",
    )

    ingestion, vector, graph = make_ingestion()
    result = ingestion.ingest_file(SESSION_ID, file_path)

    snapshot = active_generation(ingestion)
    documents = vector.get_all_documents(
        SESSION_ID,
        generation_id=snapshot.generation_id,
    )

    assert result["filename"] == "python.txt"
    assert result["chunks"] >= 1
    assert result["entities"] == 0
    assert result["relationships"] == 0
    assert result["graph_extraction_errors"] == 0

    assert documents
    assert not vector.deleted_generations

    for document in documents:
        assert document.metadata["session_id"] == SESSION_ID
        assert document.metadata["filename"] == "python.txt"
        assert document.metadata["document_id"]
        assert document.metadata["file_document_id"]

    assert_graph_untouched(graph)


def test_ingest_rejects_invalid_session_id(tmp_path):
    """Reject ingestion when the supplied session ID is invalid."""
    file_path = tmp_path / "python.txt"
    file_path.write_text("Python is a language.", encoding="utf-8")
    ingestion, vector, graph = make_ingestion()

    with pytest.raises(ValueError, match="Invalid session ID"):
        ingestion.ingest_file("invalid-session", file_path)

    assert not vector.generations
    assert_graph_untouched(graph)


def test_ingest_files_multiple_documents_stages_once(tmp_path):
    """Stage all documents in one replacement generation."""
    first = tmp_path / "first.txt"
    second = tmp_path / "second.md"

    first.write_text("Python is a programming language.", encoding="utf-8")
    second.write_text("# Python\nPython is popular.", encoding="utf-8")

    ingestion, vector, graph = make_ingestion()
    results = ingestion.ingest_files(SESSION_ID, [first, second])

    snapshot = active_generation(ingestion)
    documents = vector.get_all_documents(
        SESSION_ID,
        generation_id=snapshot.generation_id,
    )

    assert len(results) == 2
    assert results[0]["filename"] == "first.txt"
    assert results[1]["filename"] == "second.md"
    assert len(documents) >= 2
    assert not vector.deleted_generations

    assert_graph_untouched(graph)


def test_empty_batch_does_not_change_existing_generation():
    """Do not change the active corpus when the upload batch is empty."""
    ingestion, vector, graph = make_ingestion()

    before = active_generation(ingestion)

    assert ingestion.ingest_files(SESSION_ID, []) == []

    after = active_generation(ingestion)

    assert before == after
    assert not vector.generations
    assert_graph_untouched(graph)


def test_invalid_batch_does_not_change_existing_data(tmp_path):
    """Validate every file before staging a replacement generation."""
    valid_file = tmp_path / "valid.txt"
    invalid_file = tmp_path / "invalid.csv"

    valid_file.write_text("Valid content.", encoding="utf-8")
    invalid_file.write_text("a,b,c", encoding="utf-8")

    ingestion, vector, graph = make_ingestion()
    before = active_generation(ingestion)

    with pytest.raises(ValueError, match="Unsupported file type"):
        ingestion.ingest_files(SESSION_ID, [valid_file, invalid_file])

    assert active_generation(ingestion) == before
    assert not vector.generations
    assert_graph_untouched(graph)


def test_empty_documents_do_not_change_existing_data(tmp_path, monkeypatch):
    """Do not change the active corpus when all loaded documents are empty."""
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    ingestion, vector, graph = make_ingestion()
    before = active_generation(ingestion)

    monkeypatch.setattr(ingestion, "load_file", lambda path: [])

    results = ingestion.ingest_files(SESSION_ID, [file_path])

    assert results[0]["chunks"] == 0
    assert active_generation(ingestion) == before
    assert not vector.generations
    assert_graph_untouched(graph)


def test_batch_invalidates_semantic_cache_during_activation(tmp_path):
    """Invalidate the cache once when the new generation is activated."""
    file_path = tmp_path / "python.txt"
    file_path.write_text("Python is a programming language.", encoding="utf-8")

    cache = FakeSemanticCache()
    ingestion, vector, graph = make_ingestion(cache=cache)

    ingestion.ingest_files(SESSION_ID, [file_path])

    snapshot = active_generation(ingestion)

    assert cache.invalidated_sessions == [SESSION_ID]
    assert snapshot.corpus_version == "1"
    assert snapshot.generation_id in vector.get_generation_ids(SESSION_ID)
    assert_graph_untouched(graph)


def test_batch_cache_invalidation_failure_preserves_existing_data(tmp_path):
    """Preserve the active corpus if cache invalidation fails."""
    file_path = tmp_path / "python.txt"
    file_path.write_text("Python is a programming language.", encoding="utf-8")

    class BrokenCache:
        """Simulate a cache invalidation outage."""

        # pylint: disable=too-few-public-methods

        def invalidate_session_corpus(self, session_id):
            """Raise to simulate a cache outage."""
            del session_id
            raise RuntimeError("cache unavailable")

    vector = FakeVectorStore()
    ingestion, _, graph = make_ingestion(
        vector=vector,
        cache=BrokenCache(),
    )

    before = active_generation(ingestion)

    with pytest.raises(RuntimeError):
        ingestion.ingest_files(SESSION_ID, [file_path])

    after = active_generation(ingestion)

    assert after == before
    assert not vector.generations
    assert len(vector.deleted_generations) == 1
    assert_graph_untouched(graph)


def test_batch_stages_only_requested_session(tmp_path):
    """Keep generation storage isolated between sessions."""
    file_path = tmp_path / "python.txt"
    file_path.write_text("Python is a programming language.", encoding="utf-8")

    other_session_id = str(uuid4())
    ingestion, vector, graph = make_ingestion()

    ingestion.ingest_files(other_session_id, [file_path])

    assert vector.get_generation_ids(other_session_id)
    assert not vector.get_generation_ids(SESSION_ID)

    for generation_id in vector.get_generation_ids(other_session_id):
        documents = vector.get_all_documents(
            other_session_id,
            generation_id=generation_id,
        )
        assert documents
        assert all(
            item.metadata["session_id"] == other_session_id
            for item in documents
        )

    assert_graph_untouched(graph)


def test_ingest_indexes_same_chunks_in_vector_and_keyword_stores(tmp_path):
    """Stage matching chunks and document IDs in both search indexes."""
    file_path = tmp_path / "hybrid.txt"
    file_path.write_text(
        "Python supports semantic and keyword search.",
        encoding="utf-8",
    )

    keyword = FakeKeywordStore()
    ingestion, vector, graph = make_ingestion(keyword=keyword)

    result = ingestion.ingest_file(SESSION_ID, file_path)
    snapshot = active_generation(ingestion)

    vector_documents = vector.get_all_documents(
        SESSION_ID,
        generation_id=snapshot.generation_id,
    )
    keyword_documents = keyword.get_all_documents(
        SESSION_ID,
        generation_id=snapshot.generation_id,
    )

    assert result["chunks"] >= 1

    vector_ids = [
        document.metadata["document_id"]
        for document in vector_documents
    ]
    keyword_ids = [
        document.metadata["document_id"]
        for document in keyword_documents
    ]

    assert vector_ids == keyword_ids
    assert len(vector_documents) == len(keyword_documents)

    assert all(
        document.metadata["session_id"] == SESSION_ID
        for document in keyword_documents
    )

    assert_graph_untouched(graph)


def test_ingest_keeps_sessions_isolated_in_both_indexes(tmp_path):
    """Keep vector and keyword generations scoped to their sessions."""
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    requested_session = str(uuid4())
    other_session = str(uuid4())

    keyword = FakeKeywordStore()
    ingestion, vector, graph = make_ingestion(keyword=keyword)

    ingestion.ingest_files(requested_session, [file_path])

    vector_generations = vector.get_generation_ids(requested_session)
    keyword_generations = keyword.get_generation_ids(requested_session)

    assert vector_generations
    assert keyword_generations
    assert vector_generations == keyword_generations

    assert not vector.get_generation_ids(other_session)
    assert not keyword.get_generation_ids(other_session)

    for generation_id in vector_generations:
        vector_documents = vector.get_all_documents(
            requested_session,
            generation_id=generation_id,
        )
        keyword_documents = keyword.get_all_documents(
            requested_session,
            generation_id=generation_id,
        )

        assert all(
            document.metadata["session_id"] == requested_session
            for document in vector_documents
        )
        assert all(
            document.metadata["session_id"] == requested_session
            for document in keyword_documents
        )

    assert_graph_untouched(graph)


def test_keyword_indexing_failure_cleans_staged_generation(tmp_path):
    """Remove a failed staged generation without touching active data."""
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    keyword = FakeKeywordStore(fail_add=True)
    vector = FakeVectorStore()

    ingestion, _, graph = make_ingestion(
        vector=vector,
        keyword=keyword,
    )

    before = active_generation(ingestion)

    with pytest.raises(RuntimeError, match="keyword indexing failed"):
        ingestion.ingest_files(SESSION_ID, [file_path])

    assert active_generation(ingestion) == before
    assert not vector.generations
    assert not keyword.generations
    assert len(vector.deleted_generations) == 1
    assert_graph_untouched(graph)


def test_batch_supports_legacy_cache_invalidation(tmp_path):
    """Support caches exposing invalidate_session instead."""

    class LegacyCache:
        """Simulate a cache with the legacy invalidation method."""

        # pylint: disable=too-few-public-methods

        def __init__(self):
            self.invalidated_sessions = []

        def invalidate_session(self, session_id):
            """Capture the invalidated session."""
            self.invalidated_sessions.append(session_id)

    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    cache = LegacyCache()
    ingestion, vector, graph = make_ingestion(cache=cache)

    ingestion.ingest_files(SESSION_ID, [file_path])

    assert cache.invalidated_sessions == [SESSION_ID]
    assert active_generation(ingestion).generation_id
    assert vector.get_generation_ids(SESSION_ID)
    assert_graph_untouched(graph)


def test_batch_uses_persistent_corpus_activation(tmp_path):
    """Verify replacement uses persistent activation and retains old data."""
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    cache = FakePersistentSemanticCache()
    ingestion, vector, graph = make_ingestion(cache=cache)

    ingestion.ingest_files(SESSION_ID, [file_path])
    first_snapshot = active_generation(ingestion)

    ingestion.ingest_files(SESSION_ID, [file_path])
    second_snapshot = active_generation(ingestion)

    assert len(cache.activations) == 2
    assert cache.activations == [
        (SESSION_ID, first_snapshot.generation_id),
        (SESSION_ID, second_snapshot.generation_id),
    ]

    assert second_snapshot.generation_id != first_snapshot.generation_id
    assert second_snapshot.corpus_version == "2"
    assert cache.get_corpus_version(SESSION_ID) == "2"
    assert cache.generations[SESSION_ID] == second_snapshot.generation_id

    # The previous generation remains available for in-flight requests.
    assert first_snapshot.generation_id in vector.get_generation_ids(
        SESSION_ID
    )
    assert second_snapshot.generation_id in vector.get_generation_ids(
        SESSION_ID
    )

    assert not vector.deleted_generations
    assert_graph_untouched(graph)


def test_persistent_activation_failure_preserves_active_generation(
    tmp_path,
):
    """Preserve the previous corpus if persistent activation fails."""
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    cache = FakePersistentSemanticCache()
    ingestion, vector, _ = make_ingestion(cache=cache)

    ingestion.ingest_files(SESSION_ID, [file_path])

    previous_snapshot = active_generation(ingestion)
    previous_documents = vector.get_all_documents(
        SESSION_ID,
        generation_id=previous_snapshot.generation_id,
    )

    cache.fail_activation = True

    with pytest.raises(
        RuntimeError,
        match="new corpus could not be activated",
    ):
        ingestion.ingest_files(SESSION_ID, [file_path])

    after_failure = active_generation(ingestion)

    assert after_failure == previous_snapshot

    # Previous generation and its documents must remain available.
    assert vector.get_all_documents(
        SESSION_ID,
        generation_id=previous_snapshot.generation_id,
    ) == previous_documents

    assert cache.get_corpus_version(SESSION_ID) == "1"
    assert cache.generations[SESSION_ID] == previous_snapshot.generation_id

    # Only the failed replacement generation should be deleted.
    assert len(vector.deleted_generations) == 1

    deleted_session_id, deleted_generation_id = vector.deleted_generations[0]

    assert deleted_session_id == SESSION_ID
    assert deleted_generation_id != previous_snapshot.generation_id
    assert deleted_generation_id not in vector.get_generation_ids(SESSION_ID)
