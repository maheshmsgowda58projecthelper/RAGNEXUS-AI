
"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the Self-RAG application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    # ==========================================
    # Groq API 1 — RAG control tasks
    # Document relevance, query rewriting,
    # and hallucination grading
    # ==========================================
    groq_control_api_key: SecretStr
    groq_control_model: str = "openai/gpt-oss-120b"

    # ==========================================
    # Groq API 2 — Answer generation
    # ==========================================
    groq_answer_api_key: SecretStr
    groq_answer_model: str = "openai/gpt-oss-120b"

    # ==========================================
    # Groq API 3 — Knowledge Graph extraction
    # Entity and relationship extraction
    # ==========================================
    groq_graph_api_key: SecretStr
    groq_graph_model: str = "openai/gpt-oss-120b"

    # ==========================================
    # Groq API 4 — Shared answer evaluation
    # Chat and Evaluation Dashboard
    # Answer relevance, faithfulness,
    # and context relevance
    # ==========================================
    groq_evaluation_api_key: SecretStr
    groq_evaluation_model: str = "openai/gpt-oss-120b"

    # ==========================================
    # Groq API 5 — Chunk relevance evaluation
    # Shared by Chat and Evaluation Dashboard
    # Parallel evaluation worker 1
    # ==========================================
    groq_chunk_evaluation_api_key: SecretStr
    groq_chunk_evaluation_model: str = "openai/gpt-oss-120b"

    # ==========================================
    # Groq API 6 — Chunk relevance evaluation
    # Shared by Chat and Evaluation Dashboard
    # Parallel evaluation worker 2
    # ==========================================
    groq_chunk_evaluation_api_key_2: SecretStr
    groq_chunk_evaluation_model_2: str = "openai/gpt-oss-120b"

    # ==========================================
    # Neo4j AuraDB
    # ==========================================
    neo4j_uri: str
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr
    neo4j_database: str = "neo4j"

    # ==========================================
    # Upstash Redis
    # TCP URL (rediss://)
    # ==========================================
    redis_url: SecretStr | None = None
    redis_key_prefix: str = "selfrag"
    redis_socket_timeout: int = Field(default=5, ge=1)
    redis_connect_timeout: int = Field(default=5, ge=1)
    redis_required: bool = True

    # ==========================================
    # Semantic answer cache
    # ==========================================
    semantic_cache_enabled: bool = True
    semantic_cache_ttl_seconds: int = Field(default=3600, ge=60)
    semantic_cache_similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
    )
    semantic_cache_max_entries_per_session: int = Field(
        default=100,
        ge=1,
    )

    # ==========================================
    # Embeddings
    # ==========================================
    embedding_model: str = "sentence-transformers/paraphrase-MiniLM-L3-v2"

    # ==========================================
    # Retrieval and document processing
    # ==========================================
    retrieval_top_k: int = Field(default=5, ge=1)
    chunk_size: int = Field(default=800, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)

    # ==========================================
    # Session lifecycle
    # ==========================================
    session_ttl_minutes: int = Field(default=30, ge=1)
    cleanup_interval_seconds: int = Field(default=60, ge=1)
    session_storage_dir: str = ".data/sessions"
    session_registry_retention_seconds: int = Field(
        default=86400,
        ge=3600,
    )
    cleanup_max_attempts: int = Field(default=8, ge=1)
    cleanup_retry_seconds: int = Field(default=60, ge=1)

    @model_validator(mode="after")
    def validate_model_settings(self) -> "Settings":
        """Validate configuration values that depend on other settings."""
        self.validate_settings()
        return self

    def validate_settings(self) -> None:
        """Validate configuration values that depend on other settings."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
            )

    @property
    def session_ttl_seconds(self) -> int:
        """Return the configured session lifetime in seconds."""
        return self.session_ttl_minutes * 60


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache application settings."""
    return Settings()


settings = get_settings()
