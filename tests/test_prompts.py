
"""Tests for prompt templates and their compatibility aliases."""

from backend.prompts import (
    RAG_PROMPT,
    DOCUMENT_GRADER_PROMPT,
    HALLUCINATION_GRADER_PROMPT,
    ANSWER_GRADER_PROMPT,
    QUESTION_REWRITE_PROMPT,
    GRAPH_EXTRACTION_PROMPT,
    GENERATE_ANSWER_PROMPT,
    GRADE_DOCUMENTS_PROMPT,
    GRADE_HALLUCINATION_PROMPT,
    GRADE_ANSWER_PROMPT,
    REWRITE_QUESTION_PROMPT,
)


def test_all_prompt_templates_import():
    """Verify all primary prompt templates are imported."""
    prompts = [
        RAG_PROMPT,
        DOCUMENT_GRADER_PROMPT,
        HALLUCINATION_GRADER_PROMPT,
        ANSWER_GRADER_PROMPT,
        QUESTION_REWRITE_PROMPT,
        GRAPH_EXTRACTION_PROMPT,
    ]
    assert all(prompt is not None for prompt in prompts)


def test_rag_prompt_variables():
    """Verify RAG generation uses context without graph context."""
    assert set(RAG_PROMPT.input_variables) == {
        "chat_history",
        "context",
        "question",
    }


def test_document_grader_variables():
    """Verify the document grader has the expected input variables."""
    assert set(DOCUMENT_GRADER_PROMPT.input_variables) == {
        "question",
        "document",
    }


def test_hallucination_grader_variables():
    """Verify the hallucination grader has the expected input variables."""
    assert set(HALLUCINATION_GRADER_PROMPT.input_variables) == {
        "context",
        "answer",
    }


def test_answer_grader_variables():
    """Verify the answer grader has the expected input variables."""
    assert set(ANSWER_GRADER_PROMPT.input_variables) == {
        "question",
        "answer",
    }


def test_question_rewrite_variables():
    """Verify the question rewrite prompt has the expected input variables."""
    assert set(QUESTION_REWRITE_PROMPT.input_variables) == {
        "chat_history",
        "question",
    }


def test_graph_extraction_variables():
    """Verify graph extraction uses question, answer, and retrieved context."""
    assert set(GRAPH_EXTRACTION_PROMPT.input_variables) == {
        "question",
        "answer",
        "context",
    }


def test_compatibility_aliases():
    """Verify legacy prompt names reference the primary templates."""
    assert GENERATE_ANSWER_PROMPT is RAG_PROMPT
    assert GRADE_DOCUMENTS_PROMPT is DOCUMENT_GRADER_PROMPT
    assert GRADE_HALLUCINATION_PROMPT is HALLUCINATION_GRADER_PROMPT
    assert GRADE_ANSWER_PROMPT is ANSWER_GRADER_PROMPT
    assert REWRITE_QUESTION_PROMPT is QUESTION_REWRITE_PROMPT


def test_rag_prompt_formats():
    """Verify the RAG prompt formats context, history, and question."""
    result = RAG_PROMPT.format(
        chat_history="Previous discussion",
        context="Python is a programming language.",
        question="What is Python?",
    )

    assert "What is Python?" in result
    assert "Python is a programming language." in result
    assert "Previous discussion" in result


def test_graph_prompt_formats():
    """Verify graph extraction formats question, answer, and context."""
    result = GRAPH_EXTRACTION_PROMPT.format(
        question="Who created Python?",
        answer="Python was created by Guido van Rossum.",
        context="Python was created by Guido van Rossum.",
    )

    assert "Who created Python?" in result
    assert "Guido van Rossum" in result
    assert "Python was created by Guido van Rossum." in result


def test_graph_prompt_includes_entity_properties():
    """Verify graph extraction supports custom entity properties."""
    result = GRAPH_EXTRACTION_PROMPT.format(
        question="What technologies were used?",
        answer="The project used Python and PostgreSQL in 2025.",
        context="The project used Python and PostgreSQL in 2025.",
    )

    assert '"properties"' in result
    assert '"property_evidence"' in result
    assert '"property_name"' in result
    assert '"another_property"' in result


def test_graph_prompt_requires_property_evidence():
    """Verify every extracted property must have supporting evidence."""
    result = GRAPH_EXTRACTION_PROMPT.format(
        question="What technologies were used?",
        answer="The project used Python.",
        context="The project used Python.",
    )

    assert "property_evidence" in result
    assert "exact" in result.casefold()
    assert "evidence" in result.casefold()


def test_graph_prompt_restricts_unsupported_properties():
    """Verify the graph prompt prohibits unsupported property extraction."""
    result = GRAPH_EXTRACTION_PROMPT.format(
        question="Describe the project.",
        answer="The project uses Python.",
        context="The project uses Python.",
    )

    assert "unsupported" in result.casefold()
    assert "infer" in result.casefold()


def test_graph_prompt_restricts_reserved_properties():
    """Verify internal graph fields cannot be extracted as custom properties."""
    result = GRAPH_EXTRACTION_PROMPT.format(
        question="Describe the project.",
        answer="The project uses Python.",
        context="The project uses Python.",
    )

    for reserved_field in (
        "session_id",
        "entity_id",
        "provenance",
        "documents",
    ):
        assert reserved_field in result


def test_graph_prompt_includes_property_evidence_schema():
    """Verify the JSON schema maps each property to its own evidence."""
    result = GRAPH_EXTRACTION_PROMPT.format(
        question="What technologies were used?",
        answer="The project used Python in 2025.",
        context="The project used Python in 2025.",
    )

    assert '"entities"' in result
    assert '"relationships"' in result
    assert '"name"' in result
    assert '"type"' in result
    assert '"description"' in result
    assert '"evidence"' in result
    assert '"property_evidence"' in result


def test_prompt_human_messages_preserve_graph_test_compatibility():
    """Keep the exact prompt phrases recognized by graph test doubles."""
    prompt_checks = (
        (DOCUMENT_GRADER_PROMPT, "retrieved document content:"),
        (HALLUCINATION_GRADER_PROMPT, "generated answer:"),
        (HALLUCINATION_GRADER_PROMPT, "retrieved document context:"),
        (
            ANSWER_GRADER_PROMPT,
            "does the answer address the user's actual question",
        ),
        (
            QUESTION_REWRITE_PROMPT,
            "rewrite this question for accurate document retrieval",
        ),
        (
            RAG_PROMPT,
            "answer this exact question using only the retrieved document context",
        ),
    )

    for prompt, expected_phrase in prompt_checks:
        messages = prompt.format_messages(
            question="Test question",
            document="Test document",
            context="Test context",
            answer="Test answer",
            chat_history="Test history",
        )

        formatted_prompt = "\n".join(
            message.content
            for message in messages
            if isinstance(message.content, str)
        ).casefold()

        assert expected_phrase in formatted_prompt
