
"""Tests for evidence and entity validation in knowledge graphs."""

import pytest
from langchain_core.documents import Document

from backend.graph_validation import (
    _match_graph_evidence,
    _normalize_evidence,
    _validate_graph_entities,
)


@pytest.fixture(name="graph_document")
def _graph_document_fixture():
    """Provide a document containing evidence for graph validation."""
    return Document(
        page_content=(
            "Mahesh received the Excellence Award. "
            "Mahesh studied MCA from 2023 to 2025. "
            "Python is used for development. "
            "The project achieved 95 percent accuracy. "
            "CGPA: 8.5."
        ),
        metadata={"document_id": "doc-1"},
    )


@pytest.fixture(name="valid_entity")
def _valid_entity_fixture():
    """Provide a valid entity for validation tests."""
    return {
        "name": "Python",
        "type": "TECHNOLOGY",
        "description": "A programming language.",
        "evidence": "Python is used for development.",
    }


def test_normalize_evidence_matches_unicode_and_ascii_hyphens():
    """Equivalent Unicode and ASCII hyphens should match."""
    assert _normalize_evidence(
        "Human‑in-the-Loop"
    ) == _normalize_evidence(
        "Human-in-the-Loop"
    )


def test_normalize_evidence_preserves_regular_hyphens():
    """Ordinary hyphenated words should retain their hyphens."""
    assert _normalize_evidence(
        "Human-in-the-Loop"
    ) == "human-in-the-loop"


def test_normalize_evidence_joins_pdf_line_break_hyphenation():
    """A word split across a PDF line break should be rejoined."""
    assert _normalize_evidence(
        "valida-\ntion"
    ) == "validation"


def test_match_graph_evidence_accepts_unicode_hyphen():
    """Evidence with a Unicode hyphen should match the source."""
    document = Document(
        page_content="LangGraph Chatbot (Human-in-the-Loop) uses Python.",
        metadata={
            "document_id": "doc-1",
            "file_document_id": "file-1",
        },
    )

    result = _match_graph_evidence(
        "LangGraph Chatbot (Human‑in-the-Loop)",
        [document],
    )

    assert result["document_id"] == "doc-1"
    assert result["file_document_id"] == "file-1"


def test_match_graph_evidence_rejects_invented_ellipsis():
    """Evidence containing invented ellipses must not match."""
    document = Document(
        page_content="CRAG Chatbot using LangGraph with Python.",
        metadata={"document_id": "doc-1"},
    )

    with pytest.raises(
        ValueError,
        match="Graph evidence was not found",
    ):
        _match_graph_evidence(
            "CRAG Chatbot using LangGraph ... Python",
            [document],
        )


def test_validate_graph_entities_accepts_custom_entity_types(
    graph_document,
):
    """New domain-specific entity types should be accepted."""
    entities, entity_names = _validate_graph_entities(
        [
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An achievement award.",
                "evidence": "Excellence Award",
            },
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "Award recipient.",
                "evidence": "Mahesh",
            },
        ],
        [graph_document],
    )

    assert len(entities) == 2
    assert entities[0]["type"] == "AWARD"
    assert entities[1]["type"] == "PERSON"
    assert "excellence award" in entity_names
    assert "mahesh" in entity_names


def test_validate_graph_entities_removes_duplicate_names():
    """Duplicate normalized entity names should only be stored once."""
    document = Document(
        page_content="Python is used for development.",
        metadata={"document_id": "doc-1"},
    )

    entities, entity_names = _validate_graph_entities(
        [
            {
                "name": "Python",
                "type": "TECHNOLOGY",
                "description": "Programming language.",
                "evidence": "Python",
            },
            {
                "name": " python ",
                "type": "SKILL",
                "description": "A skill.",
                "evidence": "Python",
            },
        ],
        [document],
    )

    assert len(entities) == 1
    assert entities[0]["type"] == "TECHNOLOGY"
    assert entity_names == {"python"}


def test_validate_entity_properties_rejects_reserved_fields(
    graph_document,
):
    """Custom properties must not overwrite graph system fields."""
    entities, _ = _validate_graph_entities(
        [
            {
                "name": "Project Alpha",
                "type": "PROJECT",
                "description": "An example project.",
                "evidence": "The project achieved 95 percent accuracy.",
                "properties": {
                    "accuracy": "95 percent",
                    "name": "Overwritten Name",
                    "session_id": "another-session",
                    "entity_type": "UNKNOWN",
                },
                "property_evidence": {
                    "accuracy": "95 percent accuracy",
                    "name": "The project achieved 95 percent accuracy.",
                    "session_id": "The project achieved 95 percent accuracy.",
                    "entity_type": "The project achieved 95 percent accuracy.",
                },
            }
        ],
        [graph_document],
    )

    assert entities[0]["properties"] == {
        "accuracy": "95 percent",
    }


def test_validate_graph_entities_rejects_missing_description(
    graph_document,
    valid_entity,
):
    """Entities must include a non-empty description."""
    valid_entity["description"] = ""

    with pytest.raises(
        ValueError,
        match="must include a description",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_graph_entities_rejects_missing_evidence(
    graph_document,
    valid_entity,
):
    """Entities must include supporting evidence."""
    valid_entity["evidence"] = ""

    with pytest.raises(
        ValueError,
        match="must include supporting evidence",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_graph_entities_rejects_invalid_entity_type(
    graph_document,
    valid_entity,
):
    """Entity types must use valid uppercase identifier formats."""
    valid_entity["type"] = "123_INVALID"

    with pytest.raises(
        ValueError,
        match="invalid type",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_entity_properties_requires_both_optional_fields(
    graph_document,
    valid_entity,
):
    """Properties and property evidence must be supplied together."""
    valid_entity["properties"] = {
        "cgpa": 8.5,
    }

    with pytest.raises(
        ValueError,
        match="must be provided together",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_entity_properties_rejects_mismatched_keys(
    graph_document,
    valid_entity,
):
    """Property and evidence dictionaries must contain identical keys."""
    valid_entity["properties"] = {
        "cgpa": 8.5,
    }
    valid_entity["property_evidence"] = {
        "gpa": "CGPA: 8.5",
    }

    with pytest.raises(
        ValueError,
        match="keys must match exactly",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_entity_properties_rejects_missing_evidence(
    graph_document,
    valid_entity,
):
    """Every property must have non-empty supporting evidence."""
    valid_entity["properties"] = {
        "cgpa": 8.5,
    }
    valid_entity["property_evidence"] = {
        "cgpa": "",
    }

    with pytest.raises(
        ValueError,
        match="no supporting evidence",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_entity_properties_rejects_unsupported_evidence(
    graph_document,
    valid_entity,
):
    """Property evidence must match a retrieved document chunk."""
    valid_entity["properties"] = {
        "cgpa": 8.5,
    }
    valid_entity["property_evidence"] = {
        "cgpa": "CGPA: 9.9",
    }

    with pytest.raises(
        ValueError,
        match="Graph evidence was not found",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        {"nested": "value"},
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        [1, {"nested": "value"}],
        [float("nan")],
    ],
)
def test_validate_entity_properties_rejects_unsupported_values(
    graph_document,
    valid_entity,
    invalid_value,
):
    """Properties must contain supported finite JSON-compatible values."""
    valid_entity["properties"] = {
        "custom_value": invalid_value,
    }
    valid_entity["property_evidence"] = {
        "custom_value": "Python is used for development.",
    }

    with pytest.raises(
        ValueError,
        match="unsupported value",
    ):
        _validate_graph_entities(
            [valid_entity],
            [graph_document],
        )


def test_validate_entity_properties_accepts_verified_properties(
    graph_document,
    valid_entity,
):
    """Valid properties and their matching evidence should be preserved."""
    valid_entity["properties"] = {
        "cgpa": 8.5,
        "accuracy": "95 percent",
        "verified": True,
        "technologies": ["Python"],
    }
    valid_entity["property_evidence"] = {
        "cgpa": "CGPA: 8.5",
        "accuracy": "95 percent accuracy",
        "verified": "Python is used for development.",
        "technologies": "Python is used for development.",
    }

    entities, _ = _validate_graph_entities(
        [valid_entity],
        [graph_document],
    )

    assert entities[0]["properties"] == valid_entity["properties"]


def test_validate_entity_properties_omits_optional_fields(
    graph_document,
    valid_entity,
):
    """Entities without optional property fields should remain valid."""
    entities, _ = _validate_graph_entities(
        [valid_entity],
        [graph_document],
    )

    assert entities[0]["properties"] == {}


def test_validate_graph_entities_rejects_missing_document_id(
    valid_entity,
):
    """Evidence must belong to a document with a valid identifier."""
    document = Document(
        page_content="Python is used for development.",
        metadata={},
    )

    with pytest.raises(
        ValueError,
        match="without a document_id",
    ):
        _validate_graph_entities(
            [valid_entity],
            [document],
        )
