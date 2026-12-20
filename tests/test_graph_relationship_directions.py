
"""Tests for relationship validation and graph relationship directions."""

import pytest
from langchain_core.documents import Document

from backend.graph_validation import (
    _validate_graph_entities,
    _validate_graph_relationships,
)


@pytest.fixture(name="graph_document")
def _graph_document_fixture():
    """Provide evidence for relationship validation tests."""
    return Document(
        page_content=(
            "Mahesh received the Excellence Award. "
            "Mahesh studied MCA from 2023 to 2025. "
            "Python is used for development. "
            "The project achieved 95 percent accuracy. "
            "CGPA: 8.5. "
            "Mahesh studied MCA at Ramaiah Institute. "
            "Data Mining was issued by NPTEL. "
            "Mahesh worked at Acme Technologies. "
            "Project Alpha uses Python."
        ),
        metadata={"document_id": "doc-1"},
    )


@pytest.fixture(name="valid_relationship")
def _valid_relationship_fixture():
    """Provide a valid relationship for validation tests."""
    return {
        "source": "Mahesh",
        "target": "Excellence Award",
        "type": "RECEIVED_AWARD",
        "description": "Mahesh received an award.",
        "evidence": "Mahesh received the Excellence Award.",
    }


@pytest.fixture(name="relationship_entity_names")
def _relationship_entity_names_fixture(graph_document):
    """Return validated entity names for relationship tests."""
    _, entity_names = _validate_graph_entities(
        [
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "A person.",
                "evidence": "Mahesh",
            },
            {
                "name": "MCA",
                "type": "DEGREE",
                "description": "A postgraduate degree.",
                "evidence": "MCA",
            },
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An achievement award.",
                "evidence": "Excellence Award",
            },
        ],
        [graph_document],
    )
    return entity_names


def test_validate_graph_relationships_accepts_custom_types(
    graph_document,
):
    """Custom relationship types should be accepted."""
    _, entity_names = _validate_graph_entities(
        [
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "Award recipient.",
                "evidence": "Mahesh",
            },
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An award.",
                "evidence": "Excellence Award",
            },
        ],
        [graph_document],
    )

    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "Excellence Award",
                "type": "RECEIVED_AWARD",
                "description": "Received an award.",
                "evidence": "Mahesh received the Excellence Award.",
            }
        ],
        entity_names,
        [graph_document],
    )

    assert len(relationships) == 1
    assert relationships[0]["type"] == "RECEIVED_AWARD"
    assert relationships[0]["provenance"]["document_id"] == "doc-1"


def test_validate_graph_relationships_skips_unknown_entity(
    graph_document,
):
    """Relationships referencing unknown entities should be skipped."""
    _, entity_names = _validate_graph_entities(
        [
            {
                "name": "Python",
                "type": "TECHNOLOGY",
                "description": "Programming language.",
                "evidence": "Python",
            }
        ],
        [graph_document],
    )

    relationships = _validate_graph_relationships(
        [
            {
                "source": "Python",
                "target": "Unknown Framework",
                "type": "USES",
                "description": "Uses a framework.",
                "evidence": "Python is used for development.",
            }
        ],
        entity_names,
        [graph_document],
    )

    assert not relationships



def test_validate_graph_relationships_preserves_valid_relationships(
    graph_document,
):
    """Unknown endpoints must not discard other valid relationships."""
    entities, _ = _validate_graph_entities(
        [
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "A person.",
                "evidence": "Mahesh",
            },
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An achievement award.",
                "evidence": "Excellence Award",
            },
        ],
        [graph_document],
    )

    entity_name_lookup = {
        entity["name"].casefold(): entity["name"]
        for entity in entities
    }

    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "Unknown Award",
                "type": "RECEIVED",
                "description": "An unsupported endpoint.",
                "evidence": "Mahesh received the Excellence Award.",
            },
            {
                "source": "Mahesh",
                "target": "Excellence Award",
                "type": "RECEIVED_AWARD",
                "description": "Mahesh received an award.",
                "evidence": "Mahesh received the Excellence Award.",
            },
        ],
        entity_name_lookup,
        [graph_document],
    )

    assert len(relationships) == 1
    assert relationships[0]["source"] == "Mahesh"
    assert relationships[0]["target"] == "Excellence Award"


@pytest.mark.parametrize(
    ("field", "value", "error_message"),
    [
        ("description", "", "must include a description"),
        ("evidence", "", "must include supporting evidence"),
    ],
)
def test_validate_graph_relationships_rejects_missing_required_fields(
    graph_document,
    valid_relationship,
    field,
    value,
    error_message,
):
    """Relationships must include descriptions and supporting evidence."""
    _, entity_names = _validate_graph_entities(
        [
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "Award recipient.",
                "evidence": "Mahesh",
            },
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An award.",
                "evidence": "Excellence Award",
            },
        ],
        [graph_document],
    )

    valid_relationship[field] = value

    with pytest.raises(ValueError, match=error_message):
        _validate_graph_relationships(
            [valid_relationship],
            entity_names,
            [graph_document],
        )


def test_validate_relationship_properties_accepts_verified_properties(
    graph_document,
    relationship_entity_names,
):
    """Verified relationship properties should be preserved."""
    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "MCA",
                "type": "STUDIED_AT",
                "description": "Mahesh studied for an MCA.",
                "evidence": "Mahesh studied MCA from 2023 to 2025.",
                "properties": {
                    "duration": "2023 to 2025",
                    "cgpa": 8.5,
                },
                "property_evidence": {
                    "duration": "Mahesh studied MCA from 2023 to 2025.",
                    "cgpa": "CGPA: 8.5.",
                },
            }
        ],
        relationship_entity_names,
        [graph_document],
    )

    assert len(relationships) == 1
    assert relationships[0]["properties"] == {
        "duration": "2023 to 2025",
        "cgpa": 8.5,
    }
    assert relationships[0]["provenance"]["document_id"] == "doc-1"


def test_validate_relationship_properties_requires_both_optional_fields(
    graph_document,
    relationship_entity_names,
):
    """Relationship properties and property evidence must be paired."""
    with pytest.raises(
        ValueError,
        match="must be provided together",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": "Mahesh",
                    "target": "MCA",
                    "type": "STUDIED_AT",
                    "description": "Mahesh studied for an MCA.",
                    "evidence": "Mahesh studied MCA from 2023 to 2025.",
                    "properties": {
                        "duration": "2023 to 2025",
                    },
                }
            ],
            relationship_entity_names,
            [graph_document],
        )


def test_validate_relationship_properties_rejects_mismatched_keys(
    graph_document,
    relationship_entity_names,
):
    """Relationship property and evidence keys must match exactly."""
    with pytest.raises(
        ValueError,
        match="keys must match exactly",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": "Mahesh",
                    "target": "MCA",
                    "type": "STUDIED_AT",
                    "description": "Mahesh studied for an MCA.",
                    "evidence": "Mahesh studied MCA from 2023 to 2025.",
                    "properties": {
                        "duration": "2023 to 2025",
                    },
                    "property_evidence": {
                        "cgpa": "CGPA: 8.5.",
                    },
                }
            ],
            relationship_entity_names,
            [graph_document],
        )


def test_validate_relationship_properties_rejects_missing_evidence(
    graph_document,
    relationship_entity_names,
):
    """Every relationship property must have supporting evidence."""
    with pytest.raises(
        ValueError,
        match="no supporting evidence",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": "Mahesh",
                    "target": "MCA",
                    "type": "STUDIED_AT",
                    "description": "Mahesh studied for an MCA.",
                    "evidence": "Mahesh studied MCA from 2023 to 2025.",
                    "properties": {
                        "duration": "2023 to 2025",
                    },
                    "property_evidence": {
                        "duration": "",
                    },
                }
            ],
            relationship_entity_names,
            [graph_document],
        )


def test_validate_relationship_properties_rejects_unsupported_evidence(
    graph_document,
    relationship_entity_names,
):
    """Relationship property evidence must exist in retrieved chunks."""
    with pytest.raises(
        ValueError,
        match="Graph evidence was not found",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": "Mahesh",
                    "target": "MCA",
                    "type": "STUDIED_AT",
                    "description": "Mahesh studied for an MCA.",
                    "evidence": "Mahesh studied MCA from 2023 to 2025.",
                    "properties": {
                        "cgpa": 9.9,
                    },
                    "property_evidence": {
                        "cgpa": "CGPA: 9.9.",
                    },
                }
            ],
            relationship_entity_names,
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
def test_validate_relationship_properties_rejects_unsupported_values(
    graph_document,
    relationship_entity_names,
    invalid_value,
):
    """Relationship properties must use supported finite scalar values."""
    with pytest.raises(
        ValueError,
        match="unsupported value",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": "Mahesh",
                    "target": "MCA",
                    "type": "STUDIED_AT",
                    "description": "Mahesh studied for an MCA.",
                    "evidence": "Mahesh studied MCA from 2023 to 2025.",
                    "properties": {
                        "custom_value": invalid_value,
                    },
                    "property_evidence": {
                        "custom_value": (
                            "Mahesh studied MCA from 2023 to 2025."
                        ),
                    },
                }
            ],
            relationship_entity_names,
            [graph_document],
        )


def test_validate_relationship_properties_rejects_reserved_fields(
    graph_document,
    relationship_entity_names,
):
    """Relationship custom properties cannot overwrite system metadata."""
    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "MCA",
                "type": "STUDIED_AT",
                "description": "Mahesh studied for an MCA.",
                "evidence": "Mahesh studied MCA from 2023 to 2025.",
                "properties": {
                    "duration": "2023 to 2025",
                    "session_id": "another-session",
                    "relation_id": "overwritten-id",
                    "description": "Overwritten description",
                },
                "property_evidence": {
                    "duration": "Mahesh studied MCA from 2023 to 2025.",
                    "session_id": "Mahesh studied MCA from 2023 to 2025.",
                    "relation_id": "Mahesh studied MCA from 2023 to 2025.",
                    "description": "Mahesh studied MCA from 2023 to 2025.",
                },
            }
        ],
        relationship_entity_names,
        [graph_document],
    )

    assert relationships[0]["properties"] == {
        "duration": "2023 to 2025",
    }


def test_validate_relationship_properties_omits_optional_fields(
    graph_document,
    relationship_entity_names,
):
    """Relationships without custom properties should remain valid."""
    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "MCA",
                "type": "STUDIED_AT",
                "description": "Mahesh studied for an MCA.",
                "evidence": "Mahesh studied MCA from 2023 to 2025.",
            }
        ],
        relationship_entity_names,
        [graph_document],
    )

    assert len(relationships) == 1
    assert relationships[0].get("properties", {}) == {}


def test_validate_graph_relationships_preserves_multiple_relationship_types():
    """The same entity pair may have different relationship types."""
    document = Document(
        page_content=(
            "Mahesh received the Excellence Award. "
            "Mahesh was nominated for the Excellence Award."
        ),
        metadata={"document_id": "doc-1"},
    )
    _, entity_names = _validate_graph_entities(
        [
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "A person.",
                "evidence": "Mahesh",
            },
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An award.",
                "evidence": "Excellence Award",
            },
        ],
        [document],
    )

    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "Excellence Award",
                "type": "RECEIVED_AWARD",
                "description": "Mahesh received the award.",
                "evidence": "Mahesh received the Excellence Award.",
            },
            {
                "source": "Mahesh",
                "target": "Excellence Award",
                "type": "NOMINATED_FOR",
                "description": "Mahesh was nominated for the award.",
                "evidence": (
                    "Mahesh was nominated for the Excellence Award."
                ),
            },
        ],
        entity_names,
        [document],
    )

    assert len(relationships) == 2
    assert {
        relationship["type"] for relationship in relationships
    } == {
        "RECEIVED_AWARD",
        "NOMINATED_FOR",
    }


def test_validate_graph_relationships_preserves_distinct_facts_with_same_type():
    """Different facts with the same endpoints and type must be retained."""
    document = Document(
        page_content=(
            "Mahesh received the Excellence Award. "
            "Mahesh earned the Excellence Award."
        ),
        metadata={"document_id": "doc-1"},
    )
    _, entity_names = _validate_graph_entities(
        [
            {
                "name": "Mahesh",
                "type": "PERSON",
                "description": "A person.",
                "evidence": "Mahesh",
            },
            {
                "name": "Excellence Award",
                "type": "AWARD",
                "description": "An award.",
                "evidence": "Excellence Award",
            },
        ],
        [document],
    )

    relationships = _validate_graph_relationships(
        [
            {
                "source": "Mahesh",
                "target": "Excellence Award",
                "type": "RELATED_TO",
                "description": "Mahesh received the award.",
                "evidence": "Mahesh received the Excellence Award.",
                "properties": {"fact": "received"},
                "property_evidence": {
                    "fact": "Mahesh received the Excellence Award.",
                },
            },
            {
                "source": "Mahesh",
                "target": "Excellence Award",
                "type": "RELATED_TO",
                "description": "Mahesh earned the award.",
                "evidence": "Mahesh earned the Excellence Award.",
                "properties": {"fact": "earned"},
                "property_evidence": {
                    "fact": "Mahesh earned the Excellence Award.",
                },
            },
        ],
        entity_names,
        [document],
    )

    assert len(relationships) == 2
    assert {
        relationship["properties"]["fact"]
        for relationship in relationships
    } == {"received", "earned"}


# Deterministic relationship direction tests.


@pytest.mark.parametrize(
    (
        "source",
        "target",
        "source_type",
        "target_type",
        "relationship_type",
        "evidence",
    ),
    [
        (
            "MCA",
            "Ramaiah Institute",
            "DEGREE",
            "INSTITUTION",
            "STUDIED_AT",
            "Mahesh studied MCA at Ramaiah Institute.",
        ),
        (
            "Data Mining",
            "NPTEL",
            "CERTIFICATE",
            "ORGANIZATION",
            "ISSUED_BY",
            "Data Mining was issued by NPTEL.",
        ),
        (
            "Mahesh",
            "Acme Technologies",
            "PERSON",
            "ORGANIZATION",
            "WORKED_AT",
            "Mahesh worked at Acme Technologies.",
        ),
        (
            "Project Alpha",
            "Python",
            "PROJECT",
            "TECHNOLOGY",
            "USES_TECHNOLOGY",
            "Project Alpha uses Python.",
        ),
    ],
)
# pylint: disable=too-many-arguments,too-many-positional-arguments
def test_valid_relationship_directions_are_accepted(
    graph_document,
    source,
    target,
    source_type,
    target_type,
    relationship_type,
    evidence,
):
    """All mandatory relationship directions should be accepted."""
    entity_names = {
        source.lower(): source,
        target.lower(): target,
    }
    entity_types = {
        source.lower(): source_type,
        target.lower(): target_type,
    }

    relationships = _validate_graph_relationships(
        [
            {
                "source": source,
                "target": target,
                "type": relationship_type,
                "description": "A directly supported relationship.",
                "evidence": evidence,
            }
        ],
        entity_names,
        [graph_document],
        entity_types=entity_types,
    )

    assert len(relationships) == 1
    assert relationships[0]["source"] == source
    assert relationships[0]["target"] == target
    assert relationships[0]["type"] == relationship_type


@pytest.mark.parametrize(
    (
        "source",
        "target",
        "source_type",
        "target_type",
        "relationship_type",
        "evidence",
    ),
    [
        (
            "Ramaiah Institute",
            "MCA",
            "INSTITUTION",
            "DEGREE",
            "STUDIED_AT",
            "Mahesh studied MCA at Ramaiah Institute.",
        ),
        (
            "NPTEL",
            "Data Mining",
            "ORGANIZATION",
            "CERTIFICATE",
            "ISSUED_BY",
            "Data Mining was issued by NPTEL.",
        ),
        (
            "Acme Technologies",
            "Mahesh",
            "ORGANIZATION",
            "PERSON",
            "WORKED_AT",
            "Mahesh worked at Acme Technologies.",
        ),
        (
            "Python",
            "Project Alpha",
            "TECHNOLOGY",
            "PROJECT",
            "USES_TECHNOLOGY",
            "Project Alpha uses Python.",
        ),
    ],
)

# pylint: disable=too-many-arguments,too-many-positional-arguments
def test_reversed_relationship_directions_are_rejected(
    graph_document,
    source,
    target,
    source_type,
    target_type,
    relationship_type,
    evidence,
):
    """Reversed mandatory relationship directions must be rejected."""
    entity_names = {source.lower(), target.lower()}
    entity_types = {
        source.lower(): source_type,
        target.lower(): target_type,
    }

    with pytest.raises(
        ValueError,
        match="reversed direction",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": source,
                    "target": target,
                    "type": relationship_type,
                    "description": "A relationship with reversed endpoints.",
                    "evidence": evidence,
                }
            ],
            entity_names,
            [graph_document],
            entity_types=entity_types,
        )


@pytest.mark.parametrize(
    (
        "source",
        "target",
        "source_type",
        "target_type",
        "relationship_type",
        "evidence",
    ),
    [
        (
            "MCA",
            "Ramaiah Institute",
            "PERSON",
            "INSTITUTION",
            "STUDIED_AT",
            "Mahesh studied MCA at Ramaiah Institute.",
        ),
        (
            "Data Mining",
            "NPTEL",
            "PROJECT",
            "ORGANIZATION",
            "ISSUED_BY",
            "Data Mining was issued by NPTEL.",
        ),
        (
            "Mahesh",
            "Acme Technologies",
            "PERSON",
            "TECHNOLOGY",
            "WORKED_AT",
            "Mahesh worked at Acme Technologies.",
        ),
        (
            "Project Alpha",
            "Python",
            "DEGREE",
            "TECHNOLOGY",
            "USES_TECHNOLOGY",
            "Project Alpha uses Python.",
        ),
    ],
)
# pylint: disable=too-many-arguments,too-many-positional-arguments
def test_invalid_relationship_endpoint_types_are_rejected(
    graph_document,
    source,
    target,
    source_type,
    target_type,
    relationship_type,
    evidence,
):
    """Correct endpoint names with incompatible types must be rejected."""
    entity_names = {source.lower(), target.lower()}
    entity_types = {
        source.lower(): source_type,
        target.lower(): target_type,
    }

    with pytest.raises(
        ValueError,
        match="Invalid entity types",
    ):
        _validate_graph_relationships(
            [
                {
                    "source": source,
                    "target": target,
                    "type": relationship_type,
                    "description": "A relationship with invalid endpoint types.",
                    "evidence": evidence,
                }
            ],
            entity_names,
            [graph_document],
            entity_types=entity_types,
        )


def test_custom_relationship_type_remains_supported(
    graph_document,
):
    """Custom relationship types should not receive mandatory direction rules."""
    entity_names = {"nptel", "data mining"}
    entity_types = {
        "nptel": "ORGANIZATION",
        "data mining": "CERTIFICATE",
    }

    relationships = _validate_graph_relationships(
        [
            {
                "source": "NPTEL",
                "target": "Data Mining",
                "type": "CUSTOM_CREDENTIAL_ASSOCIATION",
                "description": "A custom relationship.",
                "evidence": "Data Mining was issued by NPTEL.",
            }
        ],
        entity_names,
        [graph_document],
        entity_types=entity_types,
    )

    assert len(relationships) == 1
    assert (
        relationships[0]["type"]
        == "CUSTOM_CREDENTIAL_ASSOCIATION"
    )
