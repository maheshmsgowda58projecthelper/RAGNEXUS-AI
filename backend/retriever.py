
"""Session-isolated semantic and keyword retrieval."""

import logging
import shutil
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import get_settings
from backend.keyword_store import SessionKeywordStore  # pylint: disable=unused-import
from backend.retrieval_fusion import (  # pylint: disable=unused-import
    reciprocal_rank_fusion,
)
from backend.vector_persistence import VectorIndexPersistence

logger = logging.getLogger(__name__)


class SessionVectorStore:
    """Manage independent native FAISS indexes for anonymous sessions."""

    SCHEMA_VERSION = 1

    def __init__(self, storage_dir: str | None = None) -> None:
        settings = get_settings()

        self.storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else Path(settings.session_storage_dir) / "vectors"
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.persistence = VectorIndexPersistence(
            storage_dir=self.storage_dir,
            schema_version=self.SCHEMA_VERSION,
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"token": False},
        )

        # Legacy indexes: session_id -> (index, documents, next_id).
        self._indexes: dict[
            str,
            tuple[faiss.IndexIDMap2, dict[str, dict], int],
        ] = {}

        # Immutable generation indexes:
        # (session_id, generation_id) -> (index, documents, next_id).
        self._generation_indexes: dict[
            tuple[str, str],
            tuple[faiss.IndexIDMap2, dict[str, dict], int],
        ] = {}

        self._lock = RLock()
        self._closed = False

    def _ensure_open(self) -> None:
        """Prevent operations after the store has been closed."""
        if self._closed:
            raise RuntimeError("SessionVectorStore is closed.")

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Validate session IDs to prevent unsafe filesystem paths."""
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    @staticmethod
    def _validate_generation_id(generation_id: str) -> str:
        """Validate generation IDs to prevent unsafe filesystem paths."""
        try:
            return str(UUID(generation_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid generation ID") from exc

    def _session_dir(self, session_id: str) -> Path:
        """Return the storage directory belonging to one session."""
        return self.storage_dir / self._validate_session_id(session_id)

    def _persist_index(
        self,
        session_id: str,
        index: faiss.IndexIDMap2,
        documents: dict[str, dict],
        next_id: int,
    ) -> None:
        """Persist the native legacy index and its document metadata."""
        self.persistence.persist_index(
            session_id=session_id,
            index=index,
            documents=documents,
            next_id=next_id,
        )

    def _load_index(
        self,
        session_id: str,
    ) -> tuple[faiss.IndexIDMap2, dict[str, dict], int] | None:
        """Load and validate a persisted native session index."""
        return self.persistence.load_index(session_id)

    def _get_index_state(
        self,
        session_id: str,
    ) -> tuple[faiss.IndexIDMap2 | None, dict[str, dict], int]:
        """Return the cached or persisted legacy index state."""
        state = self._indexes.get(session_id)

        if state is None:
            state = self._load_index(session_id)

        if state is None:
            return None, {}, 1

        return state

    def _get_generation_state(
        self,
        session_id: str,
        generation_id: str,
    ) -> tuple[faiss.IndexIDMap2, dict[str, dict], int] | None:
        """Return a cached or persisted generation index."""
        cache_key = (session_id, generation_id)

        state = self._generation_indexes.get(cache_key)

        if state is None:
            state = self.persistence.load_generation(
                session_id=session_id,
                generation_id=generation_id,
            )

            if state is not None:
                self._generation_indexes[cache_key] = state

        return state

    @staticmethod
    def _prepare_documents(
        session_id: str,
        documents: list[Document],
    ) -> tuple[list[dict], list[str]]:
        """Prepare document records and enforce session metadata."""
        prepared_documents = []
        document_ids = []

        for document in documents:
            document_metadata = dict(document.metadata or {})
            document_id = str(
                document_metadata.get("document_id") or uuid4()
            )

            document_metadata["document_id"] = document_id
            document_metadata["session_id"] = session_id
            document.metadata = document_metadata

            prepared_documents.append(
                {
                    "document_id": document_id,
                    "page_content": document.page_content,
                    "metadata": document_metadata,
                }
            )
            document_ids.append(document_id)

        return prepared_documents, document_ids

    def _embed_documents(
        self,
        prepared_documents: list[dict],
        document_count: int,
    ) -> np.ndarray:
        """Generate and validate document embeddings."""
        vectors = np.asarray(
            self.embeddings.embed_documents(
                [
                    record["page_content"]
                    for record in prepared_documents
                ]
            ),
            dtype=np.float32,
        )

        if vectors.ndim != 2 or vectors.shape[0] != document_count:
            raise ValueError("Invalid document embedding dimensions.")

        if vectors.shape[1] < 1:
            raise ValueError("Embedding dimension must be positive.")

        if not np.isfinite(vectors).all():
            raise ValueError("Document embeddings contain invalid values.")

        return vectors

    @staticmethod
    def _prepare_faiss_index(
        index: faiss.IndexIDMap2 | None,
        vectors: np.ndarray,
    ) -> faiss.IndexIDMap2:
        """Create a FAISS index or validate its embedding dimension."""
        if index is None:
            dimension = vectors.shape[1]

            if dimension < 1:
                raise ValueError("Embedding dimension must be positive.")

            return faiss.IndexIDMap2(
                faiss.IndexFlatL2(dimension)
            )

        if vectors.shape[1] != index.d:
            raise ValueError(
                "Document embedding dimension does not match "
                "the existing FAISS index."
            )

        return index

    @staticmethod
    def _update_faiss_index(
        index: faiss.IndexIDMap2,
        stored_documents: dict[str, dict],
        prepared_documents: list[dict],
        vectors: np.ndarray,
        next_id: int,
    ) -> int:
        """Replace existing document vectors and add new vectors."""
        document_ids = {
            record["document_id"]
            for record in prepared_documents
        }

        existing_ids = [
            int(vector_id)
            for vector_id, record in stored_documents.items()
            if record["document_id"] in document_ids
        ]

        if existing_ids:
            index.remove_ids(
                np.asarray(existing_ids, dtype=np.int64)
            )

            for vector_id in existing_ids:
                stored_documents.pop(str(vector_id), None)

        vector_ids = np.arange(
            next_id,
            next_id + len(prepared_documents),
            dtype=np.int64,
        )

        index.add_with_ids(vectors, vector_ids)

        for vector_id, record in zip(
            vector_ids,
            prepared_documents,
        ):
            stored_documents[str(int(vector_id))] = record

        return next_id + len(prepared_documents)

    def add_documents(
        self,
        session_id: str,
        documents: list[Document],
    ) -> None:
        """Add document chunks to one session's legacy FAISS index."""
        session_id = self._validate_session_id(session_id)

        with self._lock:
            self._ensure_open()

            if not documents:
                return

            index, stored_documents, next_id = self._get_index_state(
                session_id
            )

            prepared_documents, _ = self._prepare_documents(
                session_id,
                documents,
            )

            vectors = self._embed_documents(
                prepared_documents,
                len(documents),
            )

            index = self._prepare_faiss_index(index, vectors)

            next_id = self._update_faiss_index(
                index,
                stored_documents,
                prepared_documents,
                vectors,
                next_id,
            )

            self._persist_index(
                session_id,
                index,
                stored_documents,
                next_id,
            )

            self._indexes[session_id] = (
                index,
                stored_documents,
                next_id,
            )

            logger.info(
                "Indexed %s vector chunks for session %s",
                len(documents),
                session_id,
            )

    def stage_generation(
        self,
        session_id: str,
        generation_id: str,
        documents: list[Document],
    ) -> int:
        """Build and persist a new generation without changing the active one.

        The generation is stored independently. It becomes usable by callers
        that explicitly provide its generation ID after it has been staged.

        Returns:
            Number of document chunks staged.
        """
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)

        if not documents:
            raise ValueError(
                "Cannot stage a generation without document chunks."
            )

        with self._lock:
            self._ensure_open()

            cache_key = (session_id, generation_id)

            if cache_key in self._generation_indexes:
                raise ValueError(
                    "This generation is already loaded."
                )

            prepared_documents, _ = self._prepare_documents(
                session_id,
                documents,
            )

            vectors = self._embed_documents(
                prepared_documents,
                len(documents),
            )

            index = self._prepare_faiss_index(None, vectors)

            next_id = self._update_faiss_index(
                index,
                {},
                prepared_documents,
                vectors,
                1,
            )

            # persist_generation writes to a staging directory, validates
            # the files, and publishes the completed generation atomically.
            self.persistence.persist_generation(
                session_id=session_id,
                generation_id=generation_id,
                index=index,
                documents={
                    str(vector_id): record
                    for vector_id, record in enumerate(
                        prepared_documents,
                        start=1,
                    )
                },
                next_id=next_id,
            )

            state = (
                index,
                {
                    str(vector_id): record
                    for vector_id, record in enumerate(
                        prepared_documents,
                        start=1,
                    )
                },
                next_id,
            )

            self._generation_indexes[cache_key] = state

            logger.info(
                "Staged %s vector chunks for session %s, generation %s",
                len(documents),
                session_id,
                generation_id,
            )

            return len(documents)


    @staticmethod
    def _validate_top_k(k: int | None) -> int:
        """Return a validated retrieval limit."""
        top_k = (
            k if k is not None
            else get_settings().retrieval_top_k
        )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("k must be a positive integer.")

        return top_k

    def _get_search_state(
        self,
        session_id: str,
        generation_id: str | None,
    ) -> tuple[faiss.IndexIDMap2, dict[str, dict], int] | None:
        """Load the legacy or requested generation index."""
        if generation_id is not None:
            return self._get_generation_state(
                session_id,
                generation_id,
            )

        state = self._indexes.get(session_id)

        if state is None:
            state = self._load_index(session_id)

            if state is not None:
                self._indexes[session_id] = state

        return state

    def _embed_query(
        self,
        query: str,
        index: faiss.IndexIDMap2,
    ) -> np.ndarray:
        """Embed a query and validate its dimensions and values."""
        query_vector = np.asarray(
            [self.embeddings.embed_query(query)],
            dtype=np.float32,
        )

        if query_vector.shape != (1, index.d):
            raise ValueError(
                "Query embedding dimension does not match "
                "the FAISS index."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError("Query embeddings contain invalid values.")

        return query_vector

    @staticmethod
    def _build_search_results(
        session_id: str,
        stored_documents: dict[str, dict],
        vector_ids: np.ndarray,
    ) -> list[Document]:
        """Convert FAISS vector IDs into validated documents."""
        results = []

        for vector_id in vector_ids:
            if vector_id == -1:
                continue

            record = stored_documents.get(str(int(vector_id)))

            if record is None:
                raise RuntimeError(
                    "FAISS returned a vector without document metadata."
                )

            metadata = record["metadata"]

            if metadata.get("session_id") != session_id:
                raise RuntimeError(
                    "FAISS returned a document from another session."
                )

            results.append(
                Document(
                    page_content=record["page_content"],
                    metadata=dict(metadata),
                )
            )

        return results



    def similarity_search(
        self,
        session_id: str,
        query: str,
        k: int | None = None,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Search a session's legacy index or a specified generation."""
        session_id = self._validate_session_id(session_id)

        if generation_id is not None:
            generation_id = self._validate_generation_id(generation_id)

        with self._lock:
            self._ensure_open()

            top_k = self._validate_top_k(k)

            if not isinstance(query, str) or not query.strip():
                return []

            state = self._get_search_state(
                session_id,
                generation_id,
            )

            if state is None:
                return []

            index, stored_documents, _ = state

            if index.ntotal == 0:
                return []

            query_vector = self._embed_query(query, index)

            _, vector_ids = index.search(
                query_vector,
                min(top_k, index.ntotal),
            )

            return self._build_search_results(
                session_id,
                stored_documents,
                vector_ids[0],
            )


    def get_all_documents(
        self,
        session_id: str,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Return all chunks from a session or a specified generation."""
        session_id = self._validate_session_id(session_id)

        if generation_id is not None:
            generation_id = self._validate_generation_id(generation_id)

        with self._lock:
            self._ensure_open()

            if generation_id is None:
                index, stored_documents, _ = self._get_index_state(
                    session_id
                )
            else:
                state = self._get_generation_state(
                    session_id,
                    generation_id,
                )

                if state is None:
                    return []

                index, stored_documents, _ = state

            if index is None or index.ntotal == 0:
                return []

            documents = []

            for vector_id in sorted(stored_documents, key=int):
                record = stored_documents[vector_id]
                metadata = dict(record["metadata"])

                if metadata.get("session_id") != session_id:
                    raise RuntimeError(
                        "Stored document belongs to another session."
                    )

                documents.append(
                    Document(
                        page_content=record["page_content"],
                        metadata=metadata,
                    )
                )

            if len(documents) != index.ntotal:
                raise RuntimeError(
                    "FAISS index and stored document metadata are inconsistent."
                )

            return documents

    def delete_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> None:
        """Delete one staged or previously active generation."""
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)

        with self._lock:
            self._ensure_open()

            cache_key = (session_id, generation_id)
            self._generation_indexes.pop(cache_key, None)

            self.persistence.delete_generation(
                session_id=session_id,
                generation_id=generation_id,
            )

            logger.info(
                "Deleted vector generation %s for session %s",
                generation_id,
                session_id,
            )

    def delete_document(
        self,
        session_id: str,
        file_document_id: str,
    ) -> int:
        """Remove all chunks belonging to one file in the legacy index."""
        session_id = self._validate_session_id(session_id)

        if not isinstance(file_document_id, str) or not file_document_id:
            raise ValueError("file_document_id must be a non-empty string.")

        with self._lock:
            self._ensure_open()

            state = self._indexes.get(session_id)

            if state is None:
                state = self._load_index(session_id)

                if state is None:
                    return 0

            index, stored_documents, next_id = state

            vector_ids = [
                int(vector_id)
                for vector_id, record in stored_documents.items()
                if record["metadata"].get("file_document_id")
                == file_document_id
            ]

            if not vector_ids:
                return 0

            index.remove_ids(
                np.asarray(vector_ids, dtype=np.int64)
            )

            for vector_id in vector_ids:
                stored_documents.pop(str(vector_id), None)

            self._persist_index(
                session_id,
                index,
                stored_documents,
                next_id,
            )

            self._indexes[session_id] = (
                index,
                stored_documents,
                next_id,
            )

            logger.info(
                "Deleted %s chunks for document %s in session %s",
                len(vector_ids),
                file_document_id,
                session_id,
            )

            return len(vector_ids)

    def delete_session(self, session_id: str) -> None:
        """Delete all legacy and generation indexes for one session."""
        session_id = self._validate_session_id(session_id)

        with self._lock:
            self._ensure_open()

            self._indexes.pop(session_id, None)

            generation_keys = [
                key
                for key in self._generation_indexes
                if key[0] == session_id
            ]

            for key in generation_keys:
                self._generation_indexes.pop(key, None)

            session_dir = self._session_dir(session_id)

            if session_dir.exists():
                shutil.rmtree(session_dir)

            logger.info(
                "Deleted all FAISS indexes for session %s",
                session_id,
            )

    def close(self) -> None:
        """Release in-memory indexes and the embedding model."""
        with self._lock:
            if self._closed:
                return

            self._indexes.clear()
            self._generation_indexes.clear()
            self.embeddings = None
            self._closed = True

            logger.info("SessionVectorStore closed.")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
