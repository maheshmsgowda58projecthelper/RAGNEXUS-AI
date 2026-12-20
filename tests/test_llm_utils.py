
"""Tests for shared LLM utilities."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from backend.llm_utils import (
    create_chat_groq,
    invoke_prompt,
    parse_json_object,
    response_text,
    supports_keyword,
)


def make_settings():
    """Create settings containing all six Groq API configurations."""
    settings = SimpleNamespace(
        groq_control_api_key=Mock(),
        groq_control_model="control-model",
        groq_answer_api_key=Mock(),
        groq_answer_model="answer-model",
        groq_graph_api_key=Mock(),
        groq_graph_model="graph-model",
        groq_evaluation_api_key=Mock(),
        groq_evaluation_model="evaluation-model",
        groq_chunk_evaluation_api_key=Mock(),
        groq_chunk_evaluation_model="chunk-evaluation-model",
        groq_chunk_evaluation_api_key_2=Mock(),
        groq_chunk_evaluation_model_2="chunk-evaluation-model-2",
    )

    settings.groq_control_api_key.get_secret_value.return_value = "control-key"
    settings.groq_answer_api_key.get_secret_value.return_value = "answer-key"
    settings.groq_graph_api_key.get_secret_value.return_value = "graph-key"
    settings.groq_evaluation_api_key.get_secret_value.return_value = (
        "evaluation-key"
    )
    settings.groq_chunk_evaluation_api_key.get_secret_value.return_value = (
        "chunk-evaluation-key"
    )
    settings.groq_chunk_evaluation_api_key_2.get_secret_value.return_value = (
        "chunk-evaluation-key-2"
    )

    return settings


@pytest.mark.parametrize(
    (
        "configuration",
        "expected_model",
        "expected_max_tokens",
        "expected_effort",
    ),
    [
        ("control", "control-model", 2048, None),
        ("answer", "answer-model", 2048, None),
        ("graph", "graph-model", 2700, "low"),
        ("evaluation", "evaluation-model", 2048, None),
        (
            "answer_evaluation",
            "evaluation-model",
            2048,
            None,
        ),
        (
            "chunk_evaluation",
            "chunk-evaluation-model",
            2048,
            None,
        ),
        (
            "chunk_evaluation_2",
            "chunk-evaluation-model-2",
            2048,
            None,
        ),
    ],
)
def test_create_chat_groq_configurations(
    configuration,
    expected_model,
    expected_max_tokens,
    expected_effort,
):
    """Create Groq clients using the selected configuration."""
    settings = make_settings()

    with (
        patch("backend.llm_utils.get_settings", return_value=settings),
        patch("backend.llm_utils.ChatGroq") as chat_groq_mock,
    ):
        create_chat_groq(configuration, temperature=0.2)

    kwargs = chat_groq_mock.call_args.kwargs

    assert kwargs["model"] == expected_model
    assert kwargs["max_tokens"] == expected_max_tokens
    assert kwargs["reasoning_effort"] == expected_effort
    assert kwargs["temperature"] == 0.2


@pytest.mark.parametrize(
    ("configuration", "expected_api_key"),
    [
        ("control", "control-key"),
        ("answer", "answer-key"),
        ("graph", "graph-key"),
        ("evaluation", "evaluation-key"),
        ("answer_evaluation", "evaluation-key"),
        ("chunk_evaluation", "chunk-evaluation-key"),
        ("chunk_evaluation_2", "chunk-evaluation-key-2"),
    ],
)
def test_create_chat_groq_uses_correct_api_key(
    configuration,
    expected_api_key,
):
    """Verify each configuration uses its assigned API key."""
    settings = make_settings()

    with (
        patch("backend.llm_utils.get_settings", return_value=settings),
        patch("backend.llm_utils.ChatGroq") as chat_groq_mock,
    ):
        create_chat_groq(configuration)

    assert chat_groq_mock.call_args.kwargs["api_key"] == expected_api_key


def test_create_chat_groq_rejects_invalid_configuration():
    """Reject configurations not present in the configuration mapping."""
    with pytest.raises(KeyError):
        create_chat_groq("invalid")


def test_invoke_prompt_returns_llm_response():
    """Invoke a prompt and return the LLM response."""
    prompt = Mock()
    llm = Mock()
    chain = Mock()
    expected_response = Mock()

    prompt.__or__ = Mock(return_value=chain)
    chain.invoke.return_value = expected_response

    inputs = {"question": "What is RAG?"}

    result = invoke_prompt(prompt, llm, inputs)

    prompt.__or__.assert_called_once_with(llm)
    chain.invoke.assert_called_once_with(inputs)
    assert result is expected_response


def test_invoke_prompt_with_langchain_prompt():
    """Verify invocation with a real LangChain prompt template."""
    prompt = PromptTemplate.from_template("Question: {question}")
    expected_response = "RAG is retrieval-augmented generation."

    llm = RunnableLambda(lambda _: expected_response)

    result = invoke_prompt(
        prompt,
        llm,
        {"question": "What is RAG?"},
    )

    assert result == expected_response


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("  Hello world  ", "Hello world"),
        (SimpleNamespace(content="  Answer  "), "Answer"),
        (
            SimpleNamespace(
                content=[
                    {"text": "First part"},
                    {"text": "Second part"},
                ]
            ),
            "First part\nSecond part",
        ),
        (SimpleNamespace(content=[]), ""),
        (123, "123"),
    ],
)
def test_response_text(response, expected):
    """Extract readable text from different response types."""
    assert response_text(response) == expected


def test_response_text_ignores_non_dictionary_list_items():
    """Ignore unsupported content blocks when extracting response text."""
    response = SimpleNamespace(
        content=[
            {"text": "First"},
            "ignored",
            {"text": "Second"},
        ]
    )

    assert response_text(response) == "First\nSecond"


def test_response_text_ignores_non_string_text_values():
    """Ignore content blocks whose text values are not strings."""
    response = SimpleNamespace(
        content=[
            {"text": "First"},
            {"text": None},
            {"text": 123},
            {},
            {"text": "Second"},
        ]
    )

    assert response_text(response) == "First\nSecond"


def test_parse_json_object_plain_json():
    """Parse a plain JSON object."""
    result = parse_json_object(
        '{"answer": "RAG"}',
        "Invalid JSON",
        "Expected JSON object",
    )

    assert result == {"answer": "RAG"}


def test_parse_json_object_markdown_code_fence():
    """Parse JSON enclosed in a Markdown code fence."""
    result = parse_json_object(
        '```json\n{"answer": "RAG"}\n```',
        "Invalid JSON",
        "Expected JSON object",
    )

    assert result == {"answer": "RAG"}


def test_parse_json_object_embedded_in_text():
    """Extract JSON surrounded by additional response text."""
    result = parse_json_object(
        'Here is the result: {"answer": "RAG"} Thank you.',
        "Invalid JSON",
        "Expected JSON object",
    )

    assert result == {"answer": "RAG"}


def test_parse_json_object_extracts_first_valid_object():
    """Extract the first valid JSON object from response text."""
    result = parse_json_object(
        'Invalid {text} followed by {"answer": "RAG"}',
        "Invalid JSON",
        "Expected JSON object",
    )

    assert result == {"answer": "RAG"}


def test_parse_json_object_rejects_invalid_json():
    """Raise the configured error for invalid JSON."""
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_json_object(
            "This is not JSON",
            "Invalid JSON",
            "Expected JSON object",
        )


def test_parse_json_object_rejects_non_dictionary_json():
    """Reject valid JSON values that are not dictionaries."""
    with pytest.raises(ValueError, match="Expected JSON object"):
        parse_json_object(
            '["one", "two"]',
            "Invalid JSON",
            "Expected JSON object",
        )


def test_parse_json_object_rejects_json_array_with_embedded_object():
    """Reject an array even when it contains a JSON object."""
    with pytest.raises(ValueError, match="Expected JSON object"):
        parse_json_object(
            '[{"answer": "RAG"}]',
            "Invalid JSON",
            "Expected JSON object",
        )


def test_parse_json_object_without_fallback_error():
    """Preserve JSON decoding errors when fallback error handling is disabled."""
    with pytest.raises(ValueError, match="Invalid JSON") as exc_info:
        parse_json_object(
            "invalid response",
            "Invalid JSON",
            "Expected JSON object",
            catch_fallback_error=False,
        )

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_supports_keyword_positional_or_keyword():
    """Recognize positional-or-keyword parameters."""

    def example(value):
        return value

    assert supports_keyword(example, "value") is True


def test_supports_keyword_keyword_only():
    """Recognize keyword-only parameters."""

    def example(*, value):
        return value

    assert supports_keyword(example, "value") is True


def test_supports_keyword_var_keyword():
    """Recognize callables accepting arbitrary keyword arguments."""

    def example(**kwargs):
        return kwargs

    assert supports_keyword(example, "anything") is True


def test_supports_keyword_rejects_positional_only():
    """Reject positional-only parameters."""

    def example(value, /):
        return value

    assert supports_keyword(example, "value") is False


def test_supports_keyword_rejects_unknown_keyword():
    """Return False when a callable does not accept the keyword."""

    def example(value):
        return value

    assert supports_keyword(example, "unknown") is False


def test_supports_keyword_handles_uninspectable_callable():
    """Assume keyword support when the callable cannot be inspected."""
    method = Mock()

    with patch(
        "backend.llm_utils.inspect.signature",
        side_effect=ValueError("Cannot inspect callable"),
    ):
        assert supports_keyword(method, "value") is True
