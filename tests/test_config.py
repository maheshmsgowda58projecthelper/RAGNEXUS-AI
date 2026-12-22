
"""Tests for application configuration."""

# pylint: disable=redefined-outer-name

from unittest.mock import patch

import pytest
from pydantic import SecretStr, ValidationError

from backend.config import Settings, get_settings


@pytest.fixture
def configuration_data():
    """Return valid configuration values for testing."""
    return {
        "groq_control_api_key": SecretStr("control-key"),
        "groq_answer_api_key": SecretStr("answer-key"),
        "groq_graph_api_key": SecretStr("graph-key"),
        "groq_evaluation_api_key": SecretStr("evaluation-key"),
        "neo4j_uri": "neo4j+s://localhost",
        "neo4j_username": "test-user",
        "neo4j_password": SecretStr("neo4j-password"),
        "neo4j_database": "neo4j",
    }


def test_settings_load_valid_configuration(configuration_data):
    """Verify that valid configuration values are accepted."""
    settings = Settings(**configuration_data)

    assert settings.neo4j_username == "test-user"
    assert settings.neo4j_database == "neo4j"
    assert settings.redis_key_prefix == "selfrag"
    assert settings.chunk_size == 700
    assert settings.chunk_overlap == 120


def test_settings_loads_all_four_groq_configurations(configuration_data):
    """Verify that all four Groq API configurations are independent."""
    settings = Settings(**configuration_data)

    assert settings.groq_control_api_key.get_secret_value() == "control-key"
    assert settings.groq_answer_api_key.get_secret_value() == "answer-key"
    assert settings.groq_graph_api_key.get_secret_value() == "graph-key"
    assert (
        settings.groq_evaluation_api_key.get_secret_value()
        == "evaluation-key"
    )

    assert settings.groq_control_model == "openai/gpt-oss-120b"
    assert settings.groq_answer_model == "openai/gpt-oss-120b"
    assert settings.groq_graph_model == "openai/gpt-oss-120b"
    assert settings.groq_evaluation_model == "openai/gpt-oss-120b"


@pytest.mark.parametrize(
    "chunk_overlap",
    [500, 600],
)
def test_settings_reject_invalid_chunk_overlap(
    configuration_data,
    chunk_overlap,
):
    """Verify that chunk overlap must be smaller than chunk size."""
    configuration_data.update(
        {
            "chunk_size": 500,
            "chunk_overlap": chunk_overlap,
        }
    )

    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(**configuration_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("retrieval_top_k", 0),
        ("chunk_size", 99),
        ("chunk_overlap", -1),
        ("session_ttl_minutes", 0),
        ("redis_socket_timeout", 0),
        ("semantic_cache_ttl_seconds", 59),
        ("semantic_cache_similarity_threshold", 1.1),
        ("semantic_cache_max_entries_per_session", 0),
    ],
)
def test_settings_reject_invalid_field_values(
    configuration_data,
    field,
    value,
):
    """Verify that Pydantic rejects values outside field constraints."""
    configuration_data[field] = value

    with pytest.raises(ValidationError):
        Settings(**configuration_data)


def test_settings_require_graph_api_key(configuration_data):
    """Verify that the graph API key is mandatory."""
    configuration_data.pop("groq_graph_api_key")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **configuration_data)


def test_settings_require_evaluation_api_key(configuration_data):
    """Verify that the evaluation API key is mandatory."""
    configuration_data.pop("groq_evaluation_api_key")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **configuration_data)

def test_session_ttl_seconds(configuration_data):
    """Verify that session lifetime is converted to seconds."""
    settings = Settings(
        **configuration_data,
        session_ttl_minutes=45,
    )

    assert settings.session_ttl_seconds == 2700


def test_validate_settings_method(configuration_data):
    """Verify that the explicit validation method remains available."""
    settings = Settings(**configuration_data)

    settings.validate_settings()


def test_get_settings_returns_cached_instance():
    """Verify that settings are cached between calls."""
    get_settings.cache_clear()

    try:
        with patch("backend.config.Settings") as settings_mock:
            settings_mock.return_value = object()

            first = get_settings()
            second = get_settings()

            assert first is second
            settings_mock.assert_called_once()
    finally:
        get_settings.cache_clear()
