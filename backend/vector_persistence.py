"""Persistence utilities for session-isolated native FAISS indexes."""

import json
import os
import shutil
from pathlib import Path
from uuid import UUID, uuid4

import faiss


class VectorIndexPersistence:
    """Persist, load, and validate native FAISS session indexes."""

    def __init__(
        self,
        storage_dir: Path,
        schema_version: int = 1,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.schema_version = schema_version

    def _session_dir(self, session_id: str) -> Path:
        """Return the storage directory belonging to one session."""
        return self.storage_dir / session_id

    @staticmethod
    def _validate_generation_id(generation_id: str) -> str:
        """Validate and canonicalize a generation UUID."""
        try:
            return str(UUID(generation_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid corpus generation ID.") from exc

    def _generation_dir(
        self,
        session_id: str,
        generation_id: str,
    ) -> Path:
        """Return the directory belonging to one corpus generation."""
        generation_id = self._validate_generation_id(generation_id)
        return (
            self._session_dir(session_id)
            / "generations"
            / generation_id
        )

    @staticmethod
    def _index_vector_ids(index: faiss.IndexIDMap2) -> set[int]:
        """Return the numeric IDs stored in a native FAISS index."""
        return {
            int(vector_id)
            for vector_id in faiss.vector_to_array(index.id_map)
        }

    def _build_metadata(
        self,
        documents: dict[str, dict],
        next_id: int,
    ) -> dict:
        """Build the persisted metadata structure."""
        return {
            "schema_version": self.schema_version,
            "next_id": next_id,
            "documents": documents,
        }

    def _write_index_files(
        self,
        target_dir: Path,
        index: faiss.IndexIDMap2,
        documents: dict[str, dict],
        next_id: int,
    ) -> None:
        """Write a native index and its metadata into one directory."""
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / "index.faiss"
        metadata_path = target_dir / "documents.json"

        temporary_index = target_dir / "index.faiss.tmp"
        temporary_metadata = target_dir / "documents.json.tmp"

        metadata = self._build_metadata(documents, next_id)

        try:
            faiss.write_index(index, str(temporary_index))

            # Flush the FAISS file before making it available.
            with temporary_index.open("r+b") as file:
                os.fsync(file.fileno())

            with temporary_metadata.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(metadata, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_index, index_path)
            os.replace(temporary_metadata, metadata_path)

        finally:
            temporary_index.unlink(missing_ok=True)
            temporary_metadata.unlink(missing_ok=True)

    def persist_index(
        self,
        session_id: str,
        index: faiss.IndexIDMap2,
        documents: dict[str, dict],
        next_id: int,
    ) -> None:
        """Persist the existing session-level native index.

        This method preserves the legacy storage layout and public API.
        New transactional ingestion should use persist_generation().
        """
        session_dir = self._session_dir(session_id)

        self._write_index_files(
            session_dir,
            index,
            documents,
            next_id,
        )

    def persist_generation(
        self,
        session_id: str,
        generation_id: str,
        index: faiss.IndexIDMap2,
        documents: dict[str, dict],
        next_id: int,
    ) -> None:
        """Atomically publish a complete, immutable FAISS generation.

        The index and metadata are first written into a temporary directory.
        The directory is renamed to its final generation name only after
        both files have been written successfully.
        """
        generation_id = self._validate_generation_id(generation_id)
        generations_dir = self._session_dir(session_id) / "generations"
        generations_dir.mkdir(parents=True, exist_ok=True)

        final_dir = generations_dir / generation_id

        if final_dir.exists():
            raise FileExistsError(
                f"FAISS generation already exists: {generation_id}"
            )

        temporary_dir = generations_dir / (
            f".staging-{generation_id}-{uuid4().hex}"
        )

        try:
            self._write_index_files(
                temporary_dir,
                index,
                documents,
                next_id,
            )

            # Validate the staged files before publishing the directory.
            self._load_index_from_directory(
                session_id,
                temporary_dir,
            )

            # Both files become visible together through the directory rename.
            os.replace(temporary_dir, final_dir)

        finally:
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir, ignore_errors=True)

    @staticmethod
    def _check_index_files(
        session_id: str,
        index_path: Path,
        metadata_path: Path,
        legacy_path: Path,
    ) -> bool:
        """Check whether native index files exist and reject legacy indexes."""
        if not index_path.exists() and not metadata_path.exists():
            return False

        if not metadata_path.exists():
            if legacy_path.exists():
                raise RuntimeError(
                    f"Legacy LangChain FAISS index detected for "
                    f"session {session_id}. Run the explicit migration "
                    "utility before using this index."
                )

            raise RuntimeError(
                f"Missing documents.json for session {session_id}."
            )

        if not index_path.exists():
            raise RuntimeError(
                f"Missing index.faiss for session {session_id}."
            )

        return True

    @staticmethod
    def _read_native_index(
        session_id: str,
        index_path: Path,
    ) -> faiss.IndexIDMap2:
        """Read and validate the native FAISS index type."""
        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise RuntimeError(
                f"Unable to read FAISS index for session {session_id}."
            ) from exc

        if not isinstance(index, faiss.IndexIDMap2):
            raise RuntimeError(
                f"Unsupported FAISS index type for session {session_id}."
            )

        return index

    def _read_index_metadata(
        self,
        session_id: str,
        metadata_path: Path,
    ) -> tuple[dict, int]:
        """Read and validate the persisted document metadata structure."""
        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Invalid documents.json for session {session_id}."
            ) from exc

        if not isinstance(metadata, dict):
            raise RuntimeError("Invalid FAISS metadata structure.")

        if metadata.get("schema_version") != self.schema_version:
            raise RuntimeError("Unsupported FAISS metadata schema version.")

        documents = metadata.get("documents")
        next_id = metadata.get("next_id")

        if not isinstance(documents, dict):
            raise RuntimeError("Invalid FAISS document metadata.")

        if (
            not isinstance(next_id, int)
            or isinstance(next_id, bool)
            or next_id < 1
        ):
            raise RuntimeError("Invalid FAISS next vector ID.")

        return documents, next_id

    def _validate_index_metadata(
        self,
        session_id: str,
        index: faiss.IndexIDMap2,
        documents: dict,
        next_id: int,
    ) -> None:
        """Validate vector IDs, document records, and session ownership."""
        try:
            metadata_ids = {int(key) for key in documents}
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                "Invalid FAISS document vector IDs."
            ) from exc

        index_ids = self._index_vector_ids(index)

        if metadata_ids != index_ids:
            raise RuntimeError(
                f"FAISS index and metadata IDs do not match "
                f"for session {session_id}."
            )

        if any(vector_id <= 0 for vector_id in index_ids):
            raise RuntimeError("Invalid FAISS vector ID.")

        for record in documents.values():
            if not isinstance(record, dict):
                raise RuntimeError("Invalid stored document record.")

            if not isinstance(record.get("page_content"), str):
                raise RuntimeError("Invalid stored document content.")

            document_metadata = record.get("metadata")

            if not isinstance(document_metadata, dict):
                raise RuntimeError("Invalid stored document metadata.")

            if document_metadata.get("session_id") != session_id:
                raise RuntimeError(
                    "Stored document belongs to a different session."
                )

        if index_ids and next_id <= max(index_ids):
            raise RuntimeError("Invalid FAISS next vector ID.")

    def _load_index_from_directory(
        self,
        session_id: str,
        index_dir: Path,
    ) -> tuple[faiss.IndexIDMap2, dict[str, dict], int] | None:
        """Load and validate an index from a specific directory."""
        index_path = index_dir / "index.faiss"
        metadata_path = index_dir / "documents.json"
        legacy_path = index_dir / "index.pkl"

        if not self._check_index_files(
            session_id,
            index_path,
            metadata_path,
            legacy_path,
        ):
            return None

        index = self._read_native_index(session_id, index_path)
        documents, next_id = self._read_index_metadata(
            session_id,
            metadata_path,
        )

        self._validate_index_metadata(
            session_id,
            index,
            documents,
            next_id,
        )

        return index, documents, next_id

    def load_index(
        self,
        session_id: str,
    ) -> tuple[faiss.IndexIDMap2, dict[str, dict], int] | None:
        """Load and validate a persisted native session index."""
        return self._load_index_from_directory(
            session_id,
            self._session_dir(session_id),
        )

    def load_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> tuple[faiss.IndexIDMap2, dict[str, dict], int] | None:
        """Load and validate a specific immutable FAISS generation."""
        generation_dir = self._generation_dir(
            session_id,
            generation_id,
        )

        return self._load_index_from_directory(
            session_id,
            generation_dir,
        )

    def delete_generation(
        self,
        session_id: str,
        generation_id: str,
    ) -> None:
        """Delete one generation without affecting other generations."""
        generation_dir = self._generation_dir(
            session_id,
            generation_id,
        )

        if generation_dir.exists():
            shutil.rmtree(generation_dir)

    def delete_session_generations(self, session_id: str) -> None:
        """Delete all generation directories belonging to a session."""
        generations_dir = self._session_dir(session_id) / "generations"

        if generations_dir.exists():
            shutil.rmtree(generations_dir)
