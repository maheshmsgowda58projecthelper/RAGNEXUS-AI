
# pylint: disable=duplicate-code
"""Tests for custom Neo4j entity and relationship properties."""

from unittest.mock import MagicMock

import pytest

from backend.neo4j import SessionGraphStore


@pytest.fixture(name="graph_store")
def graph_store_fixture():
    # pylint: disable=duplicate-code,protected-access
    """Create a graph store with an injected mock driver."""
    store = SessionGraphStore.__new__(SessionGraphStore)
    store.database = "neo4j"
    store.driver = MagicMock()
    store._owns_driver = False
    store._closed = False
    return store


def test_add_entity_stores_custom_properties(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Pass custom entity properties to Neo4j."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {
        "entity_id": "python",
        "name": "Python",
        "entity_type": "TECHNOLOGY",
    }
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    properties = {
        "category": "Programming Language",
        "release_year": 1991,
        "is_open_source": True,
        "name": "Incorrect Name",
        "session_id": "another-session",
        "entity_type": "INCORRECT",
        "description": "Incorrect description",
        "updated_at": "invalid",
    }

    graph_store.add_entity(
        session_id=session_id,
        entity_id="python",
        name="Python",
        entity_type="TECHNOLOGY",
        properties=properties,
    )

    query = mock_session.run.call_args.args[0]
    parameters = mock_session.run.call_args.kwargs

    assert "SET e += $properties" in query
    assert parameters["properties"] == {
        "category": "Programming Language",
        "release_year": 1991,
        "is_open_source": True,
    }
    assert parameters["session_id"] == session_id


def test_write_graph_stores_custom_entity_properties(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Persist custom entity properties inside the atomic graph transaction."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    properties = {
        "category": "Programming Language",
        "release_year": 1991,
    }
    entities = [{
        "id": "python",
        "name": "Python",
        "type": "TECHNOLOGY",
        "description": "A programming language.",
        "properties": properties,
        "provenance": {"document_id": "doc-1"},
    }]

    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    graph_store.write_graph(session_id, [], entities, [])

    entity_call = next(
        call for call in mock_tx.run.call_args_list
        if "SET e += $properties" in call.args[0]
    )

    assert entity_call.kwargs["properties"] == properties
    assert entity_call.kwargs["session_id"] == session_id


def test_add_relationship_stores_custom_properties_and_evidence(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Persist custom relationship properties and supporting evidence."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {"r": "relationship"}
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    properties = {
        "duration": "2023–2025",
        "cgpa": 8.5,
    }
    evidence = "Completed MCA from 2023 to 2025 with 8.5 CGPA."

    result = graph_store.add_relationship(
        session_id=session_id,
        source_entity_id="mca",
        target_entity_id="university",
        relationship_type="STUDIED_AT",
        description="Studied MCA at the university.",
        document_id="doc-1",
        file_document_id="file-1",
        properties=properties,
        evidence=evidence,
    )

    assert result is True

    query = mock_session.run.call_args.args[0]
    parameters = mock_session.run.call_args.kwargs

    assert "SET r += $properties" in query
    assert "relation_id: $relation_id" in query
    assert parameters["properties"] == properties
    assert parameters["evidence"] == evidence
    assert parameters["document_id"] == "doc-1"
    assert parameters["file_document_id"] == "file-1"
    assert parameters["relation_id"]


def test_add_relationship_filters_reserved_properties(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Prevent custom properties from overwriting relationship metadata."""
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {"r": "relationship"}
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    graph_store.add_relationship(
        session_id="3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        source_entity_id="mca",
        target_entity_id="university",
        relationship_type="STUDIED_AT",
        properties={
            "duration": "2023–2025",
            "cgpa": 8.5,
            "session_id": "wrong-session",
            "relation_id": "wrong-id",
            "description": "wrong description",
            "evidence": "wrong evidence",
            "document_id": "wrong-document",
            "file_document_id": "wrong-file",
            "updated_at": "wrong timestamp",
        },
        evidence="Verified source evidence.",
    )

    parameters = mock_session.run.call_args.kwargs

    assert parameters["properties"] == {
        "duration": "2023–2025",
        "cgpa": 8.5,
    }
    assert parameters["evidence"] == "Verified source evidence."


def test_write_graph_stores_custom_relationship_properties(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Persist relationship-specific properties in the graph transaction."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    properties = {
        "duration": "2023–2025",
        "cgpa": 8.5,
    }
    evidence = "Completed MCA from 2023 to 2025 with 8.5 CGPA."

    entities = [
        {"id": "mca", "name": "MCA"},
        {"id": "university", "name": "Example University"},
    ]
    relationships = [{
        "source": "MCA",
        "target": "Example University",
        "type": "STUDIED_AT",
        "description": "Studied MCA at Example University.",
        "evidence": evidence,
        "properties": properties,
        "provenance": {
            "document_id": "doc-1",
            "file_document_id": "file-1",
        },
    }]

    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    graph_store.write_graph(session_id, [], entities, relationships)

    relationship_call = next(
        call for call in mock_tx.run.call_args_list
        if "relation_id: $relation_id" in call.args[0]
    )

    assert "SET r += $properties" in relationship_call.args[0]
    assert relationship_call.kwargs["properties"] == properties
    assert relationship_call.kwargs["evidence"] == evidence
    assert relationship_call.kwargs["document_id"] == "doc-1"
    assert relationship_call.kwargs["file_document_id"] == "file-1"
    assert relationship_call.kwargs["session_id"] == session_id


def test_write_graph_filters_reserved_relationship_properties(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Do not allow extracted properties to overwrite Neo4j metadata."""
    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    entities = [
        {"id": "mca", "name": "MCA"},
        {"id": "university", "name": "Example University"},
    ]
    relationships = [{
        "source": "MCA",
        "target": "Example University",
        "type": "STUDIED_AT",
        "evidence": "MCA from 2023 to 2025.",
        "properties": {
            "duration": "2023–2025",
            "session_id": "wrong-session",
            "relation_id": "wrong-id",
            "description": "wrong description",
            "evidence": "wrong evidence",
            "document_id": "wrong-document",
            "file_document_id": "wrong-file",
            "updated_at": "wrong timestamp",
        },
    }]

    graph_store.write_graph(
        "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        [],
        entities,
        relationships,
    )

    relationship_call = next(
        call for call in mock_tx.run.call_args_list
        if "relation_id: $relation_id" in call.args[0]
    )

    assert relationship_call.kwargs["properties"] == {
        "duration": "2023–2025",
    }


def test_write_graph_preserves_distinct_relationship_facts(graph_store):
    # pylint: disable=duplicate-code,protected-access
    """Keep multiple facts between the same entities as separate records."""
    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    entities = [
        {"id": "mca", "name": "MCA"},
        {"id": "university", "name": "Example University"},
    ]
    relationships = [
        {
            "source": "MCA",
            "target": "Example University",
            "type": "STUDIED_AT",
            "description": "Studied from 2023 to 2025.",
            "evidence": "MCA, 2023–2025.",
            "properties": {"duration": "2023–2025"},
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        },
        {
            "source": "MCA",
            "target": "Example University",
            "type": "STUDIED_AT",
            "description": "Graduated with 8.5 CGPA.",
            "evidence": "CGPA: 8.5.",
            "properties": {"cgpa": 8.5},
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        },
        {
            "source": "MCA",
            "target": "Example University",
            "type": "AFFILIATED_WITH",
            "description": "The institution is affiliated.",
            "evidence": "Affiliated institution.",
            "properties": {},
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        },
    ]

    graph_store.write_graph(
        "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        [],
        entities,
        relationships,
    )

    relationship_calls = [
        call for call in mock_tx.run.call_args_list
        if "relation_id: $relation_id" in call.args[0]
    ]

    assert len(relationship_calls) == 3
    assert len({
        call.kwargs["relation_id"] for call in relationship_calls
    }) == 3


def test_relationship_identity_is_stable_for_duplicate_facts():
    # pylint: disable=duplicate-code,protected-access
    """The same relationship fact should generate the same relation ID."""
    arguments = {
        "session_id": "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "source_entity_id": "mca",
        "target_entity_id": "university",
        "relationship_type": "STUDIED_AT",
        "description": "Studied MCA at the university.",
        "evidence": "MCA from 2023 to 2025.",
        "document_id": "doc-1",
        "file_document_id": "file-1",
        "properties": {"duration": "2023–2025"},
    }

    first_id = SessionGraphStore._relationship_identity(**arguments)
    second_id = SessionGraphStore._relationship_identity(**arguments)

    assert first_id == second_id


def test_relationship_identity_changes_for_different_facts():
    # pylint: disable=duplicate-code,protected-access
    """Different properties or evidence must produce distinct relationship IDs."""
    common = {
        "session_id": "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "source_entity_id": "mca",
        "target_entity_id": "university",
        "relationship_type": "STUDIED_AT",
        "document_id": "doc-1",
        "file_document_id": "file-1",
    }

    duration_id = SessionGraphStore._relationship_identity(
        **common,
        description="Studied from 2023 to 2025.",
        evidence="MCA, 2023–2025.",
        properties={"duration": "2023–2025"},
    )
    cgpa_id = SessionGraphStore._relationship_identity(
        **common,
        description="Graduated with 8.5 CGPA.",
        evidence="CGPA: 8.5.",
        properties={"cgpa": 8.5},
    )

    assert duration_id != cgpa_id


def test_retrieve_subgraph_includes_document_provenance_and_properties(
    graph_store,
):
    # pylint: disable=duplicate-code,protected-access
    """Return entity and relationship properties with document provenance."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"

    python = {
        "entity_id": "python",
        "name": "Python",
        "entity_type": "LANGUAGE",
        "category": "Programming Language",
        "release_year": 1991,
        "session_id": session_id,
        "description": "Internal description",
    }
    programming = {
        "entity_id": "programming",
        "name": "Programming",
        "entity_type": "CONCEPT",
    }
    database = {
        "entity_id": "database",
        "name": "Database",
        "entity_type": "CONCEPT",
    }

    document_relationship = MagicMock()
    document_relationship.type = "RELATED_TO"
    document_relationship.get.side_effect = {
        "relation_id": "relation-1",
        "document_id": "doc-1",
        "file_document_id": None,
        "description": "Python relates to programming.",
        "evidence": "Python is a programming language.",
        "session_id": session_id,
        "duration": None,
        "cgpa": None,
    }.get
    document_relationship.__iter__.return_value = iter({
        "relation_id": "relation-1",
        "document_id": "doc-1",
        "file_document_id": None,
        "description": "Python relates to programming.",
        "evidence": "Python is a programming language.",
        "session_id": session_id,
        "duration": "2023–2025",
        "cgpa": 8.5,
    }.items())

    file_relationship = MagicMock()
    file_relationship.type = "USED_FOR"
    file_relationship.get.side_effect = {
        "relation_id": "relation-2",
        "document_id": None,
        "file_document_id": "file-2",
        "description": "Python is used with databases.",
        "evidence": "Python can access databases.",
    }.get
    file_relationship.__iter__.return_value = iter({
        "relation_id": "relation-2",
        "document_id": None,
        "file_document_id": "file-2",
        "description": "Python is used with databases.",
        "evidence": "Python can access databases.",
        "session_id": session_id,
        "category": "custom",
    }.items())

    main_records = [
        {"source": python, "target": programming, "r": document_relationship},
        {"source": python, "target": database, "r": file_relationship},
    ]
    entity_provenance = [{
        "entity_id": "python",
        "documents": [{
            "document_id": "doc-1",
            "filename": "guide.pdf",
            "page_number": 1,
        }],
    }]
    relationship_provenance = [
        {
            "provenance_id": "doc-1",
            "documents": [{
                "document_id": "doc-1",
                "filename": "guide.pdf",
                "page_number": 1,
            }],
        },
        {
            "provenance_id": "file-2",
            "documents": [{
                "document_id": "doc-2",
                "filename": "database.pdf",
                "page_number": 3,
            }],
        },
    ]

    mock_session = MagicMock()
    mock_session.run.side_effect = [
        main_records,
        entity_provenance,
        relationship_provenance,
    ]
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.retrieve_subgraph(session_id)

    assert len(result["nodes"]) == 3
    assert len(result["relationships"]) == 2

    python_node = next(
        node for node in result["nodes"] if node["id"] == "python"
    )
    assert python_node["documents"] == [{
        "document_id": "doc-1",
        "filename": "guide.pdf",
        "page_number": 1,
    }]
    assert python_node["properties"] == {
        "category": "Programming Language",
        "release_year": 1991,
    }

    first_relationship = result["relationships"][0]
    assert first_relationship["id"] == "relation-1"
    assert first_relationship["properties"] == {
        "duration": "2023–2025",
        "cgpa": 8.5,
    }
    assert first_relationship["documents"] == [{
        "document_id": "doc-1",
        "filename": "guide.pdf",
        "page_number": 1,
    }]

    second_relationship = result["relationships"][1]
    assert second_relationship["id"] == "relation-2"
    assert second_relationship["properties"] == {"category": "custom"}
    assert second_relationship["documents"] == [{
        "document_id": "doc-2",
        "filename": "database.pdf",
        "page_number": 3,
    }]

    assert mock_session.run.call_count == 3

def test_retrieve_subgraph_preserves_multiple_relationships_between_same_entities(
    graph_store,
):
    """Preserve parallel relationships between the same two entities."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"

    source = {
        "entity_id": "mca",
        "name": "MCA",
        "entity_type": "DEGREE",
    }
    target = {
        "entity_id": "university",
        "name": "Example University",
        "entity_type": "INSTITUTION",
    }

    relationship_data = [
        {
            "relation_id": "relation-1",
            "type": "STUDIED_AT",
            "description": "Studied MCA from 2023 to 2025.",
            "evidence": "MCA, 2023–2025.",
            "duration": "2023–2025",
        },
        {
            "relation_id": "relation-2",
            "type": "STUDIED_AT",
            "description": "Graduated with 8.5 CGPA.",
            "evidence": "CGPA: 8.5.",
            "cgpa": 8.5,
        },
        {
            "relation_id": "relation-3",
            "type": "AFFILIATED_WITH",
            "description": "The institution is affiliated.",
            "evidence": "Affiliated institution.",
        },
    ]

    records = []

    for data in relationship_data:
        relationship = MagicMock()
        relationship.type = data["type"]
        relationship.get.side_effect = data.get
        relationship.__iter__.return_value = iter(data.items())

        records.append({
            "source": source,
            "target": target,
            "r": relationship,
        })

    mock_session = MagicMock()
    mock_session.run.side_effect = [records, []]

    graph_store.driver.session.return_value.__enter__.return_value = (
        mock_session
    )

    result = graph_store.retrieve_subgraph(session_id)

    assert len(result["nodes"]) == 2
    assert len(result["relationships"]) == 3

    assert {
        relationship["id"]
        for relationship in result["relationships"]
    } == {
        "relation-1",
        "relation-2",
        "relation-3",
    }

    studied_at = [
        relationship
        for relationship in result["relationships"]
        if relationship["type"] == "STUDIED_AT"
    ]

    assert len(studied_at) == 2

    assert studied_at[0]["properties"] == {"duration": "2023–2025"}
    assert studied_at[1]["properties"] == {"cgpa": 8.5}

def test_delete_document_removes_only_matching_relationships(graph_store):
    """Delete relationships from one document without affecting others."""
    mock_session = MagicMock()
    mock_tx = MagicMock()

    mock_tx.run.return_value.consume.return_value = None
    mock_tx.run.return_value.single.side_effect = [
        {"document_count": 1},
        {"orphan_count": 0},
    ]

    mock_session.execute_write.side_effect = (
        lambda callback: callback(mock_tx)
    )
    graph_store.driver.session.return_value.__enter__.return_value = (
        mock_session
    )

    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"

    result = graph_store.delete_document(
        session_id=session_id,
        file_document_id="file-1",
    )

    assert result == {
        "deleted_documents": 1,
        "deleted_orphan_entities": 0,
    }

    calls = mock_tx.run.call_args_list

    relationship_delete = calls[0]

    assert "DELETE r" in relationship_delete.args[0]
    assert relationship_delete.kwargs["file_document_id"] == "file-1"
    assert relationship_delete.kwargs["session_id"] == session_id

    assert len(calls) == 6

def test_write_graph_is_idempotent_for_duplicate_relationship_facts(
    graph_store,
):
    """Writing the same relationship twice reuses its relation ID."""
    mock_session = MagicMock()
    mock_tx = MagicMock()

    mock_session.execute_write.side_effect = (
        lambda callback: callback(mock_tx)
    )
    graph_store.driver.session.return_value.__enter__.return_value = (
        mock_session
    )

    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"

    documents = []

    entities = [
        {
            "id": "mca",
            "name": "Master of Computer Applications (MCA)",
            "type": "DEGREE",
            "description": "Postgraduate degree.",
            "properties": {},
            "provenance": {},
        },
        {
            "id": "university",
            "name": "M S Ramaiah Institute of Technology",
            "type": "INSTITUTION",
            "description": "Educational institution.",
            "properties": {},
            "provenance": {},
        },
    ]

    relationships = [
        {
            "source": "Master of Computer Applications (MCA)",
            "target": "M S Ramaiah Institute of Technology",
            "type": "STUDIED_AT",
            "description": "Studied MCA at the institution.",
            "evidence": "Studied MCA at M S Ramaiah Institute of Technology.",
            "properties": {
                "duration": "2023–2025",
                "cgpa": "8.5",
            },
            "property_evidence": {
                "duration": "Duration: 2023–2025",
                "cgpa": "CGPA: 8.5",
            },
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        }
    ]

    # First write.
    graph_store.write_graph(
        session_id=session_id,
        documents=documents,
        entities=entities,
        relationships=relationships,
    )

    # Second write with exactly the same graph data.
    graph_store.write_graph(
        session_id=session_id,
        documents=documents,
        entities=entities,
        relationships=relationships,
    )

    relationship_calls = [
        call
        for call in mock_tx.run.call_args_list
        if "relation_id: $relation_id" in call.args[0]
    ]

    assert len(relationship_calls) == 2

    first_relation_id = relationship_calls[0].kwargs["relation_id"]
    second_relation_id = relationship_calls[1].kwargs["relation_id"]

    assert first_relation_id == second_relation_id

    for relationship_call in relationship_calls:
        assert "MERGE" in relationship_call.args[0]
        assert relationship_call.kwargs["session_id"] == session_id

    assert mock_session.execute_write.call_count == 2
