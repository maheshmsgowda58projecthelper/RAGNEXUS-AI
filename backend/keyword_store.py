
"""Session-isolated keyword retrieval using SQLite FTS5."""

import json
import logging
import re
import sqlite3
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4

from langchain_core.documents import Document

from backend.config import get_settings

logger = logging.getLogger(__name__)


class SessionKeywordStore:
    """Manage session-isolated legacy and generation-based FTS5 indexes."""

    def __init__(self, database_path: str | None = None) -> None:
        settings = get_settings()

        self.database_path = (
            Path(database_path)
            if database_path is not None
            else Path(settings.session_storage_dir) / "keyword-index.sqlite3"
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = RLock()
        self._closed = False

        self._initialize_database()

    def _ensure_open(self) -> None:
        """Prevent operations after the store has been closed."""
        if self._closed:
            raise RuntimeError("SessionKeywordStore is closed.")

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Validate and normalize a session UUID."""
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    @staticmethod
    def _validate_generation_id(generation_id: str) -> str:
        """Validate and normalize a generation UUID."""
        try:
            return str(UUID(generation_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid generation ID") from exc

    def _connect(self) -> sqlite3.Connection:
        """Open a short-lived SQLite connection."""
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=10,
        )
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        """Create legacy and generation-based FTS5 indexes."""
        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                connection.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS keyword_chunks
                    USING fts5(
                        content,
                        session_id UNINDEXED,
                        document_id UNINDEXED,
                        file_document_id UNINDEXED,
                        metadata UNINDEXED,
                        tokenize = 'unicode61'
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS keyword_generations
                    USING fts5(
                        content,
                        session_id UNINDEXED,
                        generation_id UNINDEXED,
                        document_id UNINDEXED,
                        file_document_id UNINDEXED,
                        metadata UNINDEXED,
                        tokenize = 'unicode61'
                    )
                    """
                )

    @staticmethod
    def _prepare_rows(
        session_id: str,
        documents: list[Document],
    ) -> list[tuple]:
        """Prepare document records for SQLite insertion."""
        rows = []

        for document in documents:
            metadata = dict(document.metadata or {})
            metadata["session_id"] = session_id

            document_id = str(
                metadata.get("document_id") or uuid4()
            )
            file_document_id = str(
                metadata.get("file_document_id") or ""
            )

            metadata["document_id"] = document_id
            document.metadata = metadata

            rows.append(
                (
                    document.page_content,
                    session_id,
                    document_id,
                    file_document_id,
                    json.dumps(metadata),
                )
            )

        return rows

    @staticmethod
    def _rows_to_documents(rows) -> list[Document]:
        """Convert SQLite result rows into LangChain documents."""
        documents = []

        for row in rows:
            documents.append(
                Document(
                    page_content=row["content"],
                    metadata=json.loads(row["metadata"]),
                )
            )

        return documents

    def add_documents(
        self,
        session_id: str,
        documents: list[Document],
    ) -> None:
        """Index document chunks in the legacy session index."""
        if not documents:
            return

        session_id = self._validate_session_id(session_id)
        rows = self._prepare_rows(session_id, documents)

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                connection.executemany(
                    """
                    DELETE FROM keyword_chunks
                    WHERE session_id = ? AND document_id = ?
                    """,
                    [
                        (session_id, row[2])
                        for row in rows
                    ],
                )

                connection.executemany(
                    """
                    INSERT INTO keyword_chunks (
                        content,
                        session_id,
                        document_id,
                        file_document_id,
                        metadata
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )

        logger.info(
            "Indexed %s legacy keyword chunks for session %s",
            len(rows),
            session_id,
        )

    def stage_generation(
        self,
        session_id: str,
        generation_id: str,
        documents: list[Document],
    ) -> int:
        """Atomically stage keyword chunks for a new corpus generation."""
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)

        if not documents:
            raise ValueError(
                "Cannot stage a generation without document chunks."
            )

        rows = self._prepare_rows(session_id, documents)

        generation_rows = [
            (
                row[0],
                session_id,
                generation_id,
                row[2],
                row[3],
                row[4],
            )
            for row in rows
        ]

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                # Acquire a write reservation before checking for duplicates.
                # This prevents two writers from staging the same generation
                # concurrently through separate SQLite connections.
                connection.execute("BEGIN IMMEDIATE")

                existing = connection.execute(
                    """
                    SELECT 1
                    FROM keyword_generations
                    WHERE session_id = ?
                      AND generation_id = ?
                    LIMIT 1
                    """,
                    (session_id, generation_id),
                ).fetchone()

                if existing is not None:
                    raise ValueError(
                        "Keyword generation already exists."
                    )

                connection.executemany(
                    """
                    INSERT INTO keyword_generations (
                        content,
                        session_id,
                        generation_id,
                        document_id,
                        file_document_id,
                        metadata
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    generation_rows,
                )

        logger.info(
            "Staged %s keyword chunks for session %s generation %s",
            len(generation_rows),
            session_id,
            generation_id,
        )

        return len(generation_rows)

    @staticmethod
    def _build_match_query(query: str) -> str:
        """Convert user text into a safe FTS5 token query."""
        tokens = re.findall(r"[\w]+", query, flags=re.UNICODE)

        if not tokens:
            return ""

        return " OR ".join(
            f'"{token.replace(chr(34), chr(34) * 2)}"'
            for token in tokens
        )

    @staticmethod
    def _validate_top_k(k: int | None) -> int:
        """Validate the requested retrieval result count."""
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

    def keyword_search(
        self,
        session_id: str,
        query: str,
        k: int | None = None,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Retrieve matching chunks from a legacy index or generation."""
        session_id = self._validate_session_id(session_id)

        if generation_id is not None:
            generation_id = self._validate_generation_id(
                generation_id
            )

        if not isinstance(query, str) or not query.strip():
            return []

        top_k = self._validate_top_k(k)
        match_query = self._build_match_query(query)

        if not match_query:
            return []

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                if generation_id is None:
                    rows = connection.execute(
                        """
                        SELECT
                            content,
                            metadata,
                            bm25(keyword_chunks) AS rank
                        FROM keyword_chunks
                        WHERE keyword_chunks MATCH ?
                          AND session_id = ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (match_query, session_id, top_k),
                    ).fetchall()

                else:
                    rows = connection.execute(
                        """
                        SELECT
                            content,
                            metadata,
                            bm25(keyword_generations) AS rank
                        FROM keyword_generations
                        WHERE keyword_generations MATCH ?
                          AND session_id = ?
                          AND generation_id = ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (
                            match_query,
                            session_id,
                            generation_id,
                            top_k,
                        ),
                    ).fetchall()

        return self._rows_to_documents(rows)

    def get_all_documents(
        self,
        session_id: str,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Return all chunks from a legacy index or selected generation."""
        session_id = self._validate_session_id(session_id)

        if generation_id is not None:
            generation_id = self._validate_generation_id(
                generation_id
            )

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                if generation_id is None:
                    rows = connection.execute(
                        """
                        SELECT content, metadata
                        FROM keyword_chunks
                        WHERE session_id = ?
                        ORDER BY rowid
                        """,
                        (session_id,),
                    ).fetchall()

                else:
                    rows = connection.execute(
                        """
                        SELECT content, metadata
                        FROM keyword_generations
                        WHERE session_id = ?
                          AND generation_id = ?
                        ORDER BY rowid
                        """,
                        (session_id, generation_id),
                    ).fetchall()

        return self._rows_to_documents(rows)

    def delete_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> int:
        """Delete one generation without affecting other generations."""
        session_id = self._validate_session_id(session_id)
        generation_id = self._validate_generation_id(generation_id)

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    DELETE FROM keyword_generations
                    WHERE session_id = ?
                      AND generation_id = ?
                    """,
                    (session_id, generation_id),
                )

                deleted_count = cursor.rowcount

        logger.info(
            "Deleted %s keyword chunks for session %s generation %s",
            deleted_count,
            session_id,
            generation_id,
        )

        return deleted_count

    def delete_document(
        self,
        session_id: str,
        file_document_id: str,
    ) -> int:
        """Delete only the requested file's legacy keyword chunks."""
        session_id = self._validate_session_id(session_id)

        if not isinstance(file_document_id, str) or not file_document_id:
            raise ValueError("file_document_id must be a non-empty string.")

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    DELETE FROM keyword_chunks
                    WHERE session_id = ? AND file_document_id = ?
                    """,
                    (session_id, file_document_id),
                )

                deleted_count = cursor.rowcount

        return deleted_count

    def delete_session(self, session_id: str) -> None:
        """Delete legacy and generation indexes for one session."""
        session_id = self._validate_session_id(session_id)

        with self._lock:
            self._ensure_open()

            with self._connect() as connection:
                connection.execute(
                    """
                    DELETE FROM keyword_chunks
                    WHERE session_id = ?
                    """,
                    (session_id,),
                )

                connection.execute(
                    """
                    DELETE FROM keyword_generations
                    WHERE session_id = ?
                    """,
                    (session_id,),
                )

        logger.info(
            "Deleted all keyword index records for session %s",
            session_id,
        )

    def close(self) -> None:
        """Mark the store as closed."""
        with self._lock:
            self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
