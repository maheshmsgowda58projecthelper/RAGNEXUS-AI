"""Session-isolated document loading, chunking and hybrid indexing."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from charset_normalizer import from_path
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings
from backend.corpus_coordinator import CorpusCoordinator

logger = logging.getLogger(__name__)


@dataclass
class PreparedFile:
    """Hold prepared document chunks and metadata for one uploaded file."""

    path: Path
    document_hash: str
    chunks: list[Document]


class DocumentIngestion:
    """Load, split and stage documents for one isolated session."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

    def __init__(
        self,
        vector_store,
        graph_store=None,
        llm=None,
        **options,
    ) -> None:
        """Initialize ingestion and generation-management dependencies.

        Graph and LLM arguments remain available for compatibility.
        Document ingestion never performs graph extraction or LLM calls.

        Pass the same CorpusCoordinator instance used by the RAG workflow.
        """
        del graph_store, llm

        settings = get_settings()

        allowed_options = {
            "chunk_size",
            "chunk_overlap",
            "semantic_cache",
            "keyword_store",
            "corpus_coordinator",
        }
        unexpected_options = set(options) - allowed_options

        if unexpected_options:
            names = ", ".join(sorted(unexpected_options))
            raise TypeError(f"Unexpected ingestion options: {names}")

        self.vector_store = vector_store
        self.keyword_store = options.get("keyword_store")
        self.semantic_cache = options.get("semantic_cache")
        self.corpus_coordinator = (
            options.get("corpus_coordinator") or CorpusCoordinator()
        )

        self.chunk_size = options.get(
            "chunk_size",
            settings.chunk_size,
        )
        self.chunk_overlap = options.get(
            "chunk_overlap",
            settings.chunk_overlap,
        )

        if (
            isinstance(self.chunk_size, bool)
            or not isinstance(self.chunk_size, int)
        ):
            raise ValueError("chunk_size must be an integer.")

        if self.chunk_size < 100:
            raise ValueError("chunk_size must be at least 100.")

        if (
            isinstance(self.chunk_overlap, bool)
            or not isinstance(self.chunk_overlap, int)
        ):
            raise ValueError("chunk_overlap must be an integer.")

        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller "
                "than chunk_size."
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
        )

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Validate and normalize a session UUID."""
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    @classmethod
    def load_file(cls, file_path: str | Path) -> list[Document]:
        """Load one supported document from disk."""
        path = Path(file_path)

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")

        extension = path.suffix.lower()

        if extension not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {sorted(cls.SUPPORTED_EXTENSIONS)}"
            )

        if extension == ".pdf":
            reader = PdfReader(str(path))
            documents = [
                Document(
                    page_content=page.extract_text() or "",
                    metadata={
                        "source": str(path),
                        "page": page_number,
                    },
                )
                for page_number, page in enumerate(reader.pages)
            ]
        else:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                detected = from_path(path).best()

                if detected is None:
                    raise

                content = str(detected)

            documents = [
                Document(
                    page_content=content,
                    metadata={"source": str(path)},
                )
            ]

        for document in documents:
            document.metadata["filename"] = path.name
            document.metadata["source"] = str(path)

        return documents

    @staticmethod
    def _document_id(path: Path) -> str:
        """Generate a stable identifier from the file contents."""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _prepare_file(
        self,
        session_id: str,
        file_path: str | Path,
    ) -> PreparedFile:
        """Load, split and prepare one file without mutating any store."""
        path = Path(file_path)
        loaded_documents = self.load_file(path)
        document_hash = self._document_id(path)

        if not loaded_documents:
            return PreparedFile(path, document_hash, [])

        chunks = self.splitter.split_documents(loaded_documents)
        prepared_chunks = []

        for index, chunk in enumerate(chunks):
            metadata = dict(chunk.metadata)

            metadata.update({
                "session_id": session_id,
                "document_id": f"{document_hash}:{index}",
                "file_document_id": document_hash,
                "filename": path.name,
                "chunk_index": index,
            })

            prepared_chunks.append(
                Document(
                    page_content=chunk.page_content,
                    metadata=metadata,
                )
            )

        return PreparedFile(
            path=path,
            document_hash=document_hash,
            chunks=prepared_chunks,
        )

    def _session_stores(self) -> list:
        """Return the configured retrieval stores."""
        stores = [self.vector_store]

        if self.keyword_store is not None:
            stores.append(self.keyword_store)

        return stores

    def _validate_store_capabilities(self) -> None:
        """Ensure each store supports generation staging and cleanup."""
        required_methods = (
            "stage_generation",
            "get_all_documents",
            "delete_generation",
        )

        for store in self._session_stores():
            missing = [
                method
                for method in required_methods
                if not callable(getattr(store, method, None))
            ]

            if missing:
                raise TypeError(
                    f"{type(store).__name__} does not support "
                    f"generation ingestion methods: {', '.join(missing)}"
                )

    @staticmethod
    def _expected_document_ids(
        documents: list[Document],
    ) -> set[str]:
        """Return the expected chunk identifiers for a staged corpus."""
        return {
            str(document.metadata["document_id"])
            for document in documents
        }

    def _validate_staged_store(
        self,
        store,
        session_id: str,
        generation_id: str,
        expected_ids: set[str],
    ) -> None:
        """Verify that a staged generation contains all expected chunks."""
        actual_documents = store.get_all_documents(
            session_id,
            generation_id=generation_id,
        )

        actual_ids = {
            str(document.metadata.get("document_id"))
            for document in actual_documents
        }

        if actual_ids != expected_ids:
            raise RuntimeError(
                f"Staged generation validation failed for "
                f"{type(store).__name__}: expected {len(expected_ids)} "
                f"chunks, found {len(actual_ids)}."
            )

    def _stage_generation(
        self,
        session_id: str,
        generation_id: str,
        documents: list[Document],
    ) -> None:
        """Stage and validate the same chunks in all retrieval stores."""
        self._validate_store_capabilities()

        expected_ids = self._expected_document_ids(documents)

        if not expected_ids:
            raise ValueError(
                "Cannot stage a corpus without document chunks."
            )

        for store in self._session_stores():
            inserted = store.stage_generation(
                session_id,
                generation_id,
                documents,
            )

            if inserted != len(documents):
                raise RuntimeError(
                    f"{type(store).__name__} staged {inserted} chunks; "
                    f"expected {len(documents)}."
                )

            self._validate_staged_store(
                store,
                session_id,
                generation_id,
                expected_ids,
            )

    def _delete_staged_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> None:
        """Remove an inactive staged generation after a failed operation."""
        for store in self._session_stores():
            try:
                store.delete_generation(
                    session_id,
                    generation_id,
                )
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception(
                    "Could not remove staged generation %s from %s",
                    generation_id,
                    type(store).__name__,
                )

    def _new_cache_version(self, session_id: str) -> str:
        """Invalidate the old cache and return the advanced version.

        This is a compatibility fallback for semantic-cache implementations
        that do not yet provide atomic corpus-generation activation.
        """
        if self.semantic_cache is None:
            current = self.corpus_coordinator.snapshot(
                session_id
            ).corpus_version
            return str(int(current) + 1)

        invalidate = getattr(
            self.semantic_cache,
            "invalidate_session_corpus",
            None,
        )

        if callable(invalidate):
            invalidate(session_id)

            get_version = getattr(
                self.semantic_cache,
                "get_corpus_version",
                None,
            )

            if not callable(get_version):
                raise TypeError(
                    "Semantic cache must provide get_corpus_version() "
                    "when using invalidate_session_corpus()."
                )

            return str(get_version(session_id))

        invalidate = getattr(
            self.semantic_cache,
            "invalidate_session",
            None,
        )

        if not callable(invalidate):
            raise TypeError(
                "Semantic cache must provide "
                "invalidate_session_corpus() or invalidate_session()."
            )

        invalidate(session_id)

        current = self.corpus_coordinator.snapshot(
            session_id
        ).corpus_version

        return str(int(current) + 1)


    def _activate_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> None:
        """Persist and publish the newly staged corpus generation."""
        activate_persistently = getattr(
            self.semantic_cache,
            "activate_corpus_generation",
            None,
        )

        if callable(activate_persistently):

            def get_new_version() -> str:
                return activate_persistently(
                    session_id,
                    generation_id,
                )

        else:

            def get_new_version() -> str:
                return self._new_cache_version(session_id)

        self.corpus_coordinator.activate_with_cache_version(
            session_id,
            generation_id,
            get_new_version,
        )


    @staticmethod
    def _empty_result(prepared_file: PreparedFile) -> dict:
        """Build a result for a file that produced no chunks."""
        return {
            "filename": prepared_file.path.name,
            "document_id": prepared_file.document_hash,
            "chunks": 0,
            "entities": 0,
            "relationships": 0,
            "graph_extraction_errors": 0,
        }

    def _build_results(
        self,
        prepared_files: list[PreparedFile],
    ) -> list[dict]:
        """Build ingestion summaries without performing graph extraction."""
        return [
            {
                "filename": item.path.name,
                "document_id": item.document_hash,
                "chunks": len(item.chunks),
                "entities": 0,
                "relationships": 0,
                "graph_extraction_errors": 0,
            }
            for item in prepared_files
        ]

    def ingest_file(
        self,
        session_id: str,
        file_path: str | Path,
    ) -> dict:
        """Replace the session corpus with one uploaded file."""
        results = self.ingest_files(session_id, [file_path])
        return results[0]

    def ingest_files(
        self,
        session_id: str,
        file_paths: list[str | Path],
    ) -> list[dict]:
        """Replace the session corpus using staged retrieval generations.

        All files are prepared before any index is changed. New vector and
        keyword indexes are staged and validated before cache invalidation
        and activation.

        The active generation is not deleted here. If preparation, staging,
        validation, or activation fails before Redis commits the new
        generation, the previous generation remains available.

        No LLM calls, graph extraction, or Neo4j operations occur here.
        """
        session_id = self._validate_session_id(session_id)
        paths = list(file_paths)

        if not paths:
            return []

        prepared_files = [
            self._prepare_file(session_id, file_path)
            for file_path in paths
        ]

        indexed_documents = [
            chunk
            for prepared_file in prepared_files
            for chunk in prepared_file.chunks
        ]

        if not indexed_documents:
            return [
                self._empty_result(item)
                for item in prepared_files
            ]

        generation_id = str(uuid4())

        try:
            self._stage_generation(
                session_id,
                generation_id,
                indexed_documents,
            )
        except Exception:
            self._delete_staged_generation(
                session_id,
                generation_id,
            )
            logger.exception(
                "Failed to stage corpus generation %s for session %s",
                generation_id,
                session_id,
            )
            raise

        try:
            self._activate_generation(
                session_id,
                generation_id,
            )
        except Exception as exc:
            self._delete_staged_generation(
                session_id,
                generation_id,
            )
            logger.exception(
                "Could not activate corpus generation %s for session %s",
                generation_id,
                session_id,
            )
            raise RuntimeError(
                "Document indexes were staged, but the new corpus "
                "could not be activated. The previous corpus remains active."
            ) from exc

        results = self._build_results(prepared_files)

        logger.info(
            "Activated corpus generation %s with %s file(s), %s chunk(s), "
            "and %s retrieval store(s) for session %s",
            generation_id,
            len(prepared_files),
            len(indexed_documents),
            len(self._session_stores()),
            session_id,
        )

        return results
