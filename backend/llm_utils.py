
"""Shared utilities for LLM response handling and initialization."""

import inspect
import json
import logging
import re
from typing import Any, Literal

import httpx
from groq._constants import DEFAULT_CONNECTION_LIMITS, DEFAULT_TIMEOUT
from langchain_core.prompts import BasePromptTemplate
from langchain_groq import ChatGroq

from backend.config import get_settings


logger = logging.getLogger(__name__)

GroqConfiguration = Literal[
    "control",
    "answer",
    "graph",
    "evaluation",
    "answer_evaluation",
    "chunk_evaluation",
    "chunk_evaluation_2",
]

_RATE_LIMIT_HEADERS = (
    "retry-after",
    "retry-after-ms",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
)


def _log_groq_rate_limit(
    configuration: str,
    response: httpx.Response,
) -> None:
    """Log rate-limit response metadata without exposing sensitive data."""
    if response.status_code != 429:
        return

    rate_limit_details = {
        header: response.headers.get(header)
        for header in _RATE_LIMIT_HEADERS
        if response.headers.get(header) is not None
    }

    logger.warning(
        "Groq rate limit detected: configuration=%s status=%s "
        "rate_limit_headers=%s",
        configuration,
        response.status_code,
        rate_limit_details,
    )


def create_chat_groq(
    configuration: GroqConfiguration,
    temperature: float = 0,
) -> ChatGroq:
    """Create a ChatGroq client using the selected API configuration."""
    settings = get_settings()

    configurations = {
        # API 1 — RAG control.
        "control": (
            settings.groq_control_api_key,
            settings.groq_control_model,
        ),

        # API 2 — Answer generation.
        "answer": (
            settings.groq_answer_api_key,
            settings.groq_answer_model,
        ),

        # API 3 — Knowledge Graph extraction.
        "graph": (
            settings.groq_graph_api_key,
            settings.groq_graph_model,
        ),

        # API 4 — Shared answer evaluation.
        "evaluation": (
            settings.groq_evaluation_api_key,
            settings.groq_evaluation_model,
        ),

        # Backward-compatible alias for API 4.
        "answer_evaluation": (
            settings.groq_evaluation_api_key,
            settings.groq_evaluation_model,
        ),

        # API 5 — Chunk relevance evaluation worker 1.
        "chunk_evaluation": (
            settings.groq_chunk_evaluation_api_key,
            settings.groq_chunk_evaluation_model,
        ),

        # API 6 — Chunk relevance evaluation worker 2.
        "chunk_evaluation_2": (
            settings.groq_chunk_evaluation_api_key_2,
            settings.groq_chunk_evaluation_model_2,
        ),
    }

    api_key, model = configurations[configuration]

    is_graph = configuration == "graph"
    is_chunk_evaluation = configuration in (
        "chunk_evaluation",
        "chunk_evaluation_2",
    )

    http_client = None

    if is_chunk_evaluation:
        http_client = httpx.Client(
            timeout=DEFAULT_TIMEOUT,
            limits=DEFAULT_CONNECTION_LIMITS,
            follow_redirects=True,
            event_hooks={
                "response": [
                    lambda response: _log_groq_rate_limit(
                        configuration,
                        response,
                    )
                ]
            },
        )

    return ChatGroq(
        api_key=api_key.get_secret_value(),
        model=model,
        temperature=temperature,
        max_tokens=2700 if is_graph else 2048,
        reasoning_effort="low" if is_graph else None,
        http_client=http_client,
    )


def invoke_prompt(
    prompt: BasePromptTemplate,
    llm: Any,
    inputs: dict,
) -> Any:
    """Invoke an LLM using a LangChain prompt and input dictionary."""
    return (prompt | llm).invoke(inputs)


def response_text(response: Any) -> str:
    """Extract readable text from an LLM response."""
    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and isinstance(item.get("text"), str)
        ).strip()

    return str(content).strip()


def _extract_json_object(
    text: str,
    catch_fallback_error: bool,
) -> dict:
    """Find and decode the first valid JSON object in response text."""
    decoder = json.JSONDecoder()
    last_error = None

    for index, character in enumerate(text):
        if character != "{":
            continue

        try:
            result, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue

        if isinstance(result, dict):
            return result

    if not catch_fallback_error and last_error is not None:
        raise last_error

    raise ValueError(
        "No valid JSON object found in the response."
    ) from last_error


def parse_json_object(
    text: str,
    invalid_json_message: str,
    invalid_object_message: str,
    catch_fallback_error: bool = True,
) -> dict:
    """Parse a JSON object from an LLM response.

    Supports JSON enclosed in Markdown code fences or surrounded by
    additional response text.
    """
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        try:
            result = _extract_json_object(
                cleaned,
                catch_fallback_error,
            )
        except (ValueError, json.JSONDecodeError) as fallback_exc:
            raise ValueError(invalid_json_message) from fallback_exc or exc

    if not isinstance(result, dict):
        raise ValueError(invalid_object_message)

    return result


def supports_keyword(method: Any, keyword: str) -> bool:
    """Check whether a callable accepts a specific keyword argument."""
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return True

    return any(
        (
            parameter.name == keyword
            and parameter.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
