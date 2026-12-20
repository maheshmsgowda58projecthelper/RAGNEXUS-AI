
"""Unit tests for session-isolated Neo4j graph operations."""

from unittest.mock import MagicMock

import pytest

from backend.neo4j import SessionGraphStore


@pytest.fixture(name="graph_store")
def graph_store_fixture():
    # pylint: disable=protected-access
    """Create a graph store without connecting to AuraDB."""
    store = SessionGraphStore.__new__(SessionGraphStore)
    store.database = "neo4j"
    store.driver = MagicMock()
    store._owns_driver = False
    store._closed = False
    return store


def test_constructor_uses_injected_driver(monkeypatch):
    # pylint: disable=protected-access
    """Use an injected driver without creating a Neo4j connection."""
    settings = MagicMock()
    settings.neo4j_database = "neo4j"
    monkeypatch.setattr("backend.neo4j.get_settings", lambda: settings)

    driver = MagicMock()
    store = SessionGraphStore(driver=driver)

    assert store.driver is driver
    assert store.database == "neo4j"
    assert store._owns_driver is False
    assert store._closed is False
    driver.verify_connectivity.assert_not_called()
    driver.close.assert_not_called()


def test_constructor_creates_and_verifies_driver(monkeypatch):
    # pylint: disable=protected-access
    """Create a driver using configured Neo4j credentials."""
    settings = MagicMock()
    settings.neo4j_database = "neo4j"
    settings.neo4j_uri = "neo4j+s://example.databases.neo4j.io"
    settings.neo4j_username = "neo4j"
    settings.neo4j_password.get_secret_value.return_value = "test-password"

    driver = MagicMock()
    driver_factory = MagicMock(return_value=driver)

    monkeypatch.setattr("backend.neo4j.get_settings", lambda: settings)
    monkeypatch.setattr("backend.neo4j.GraphDatabase.driver", driver_factory)

    store = SessionGraphStore()

    driver_factory.assert_called_once_with(
        settings.neo4j_uri,
        auth=("neo4j", "test-password"),
    )
    driver.verify_connectivity.assert_called_once()
    driver.close.assert_not_called()
    assert store.driver is driver
    assert store._owns_driver is True
    assert store._closed is False


def test_constructor_closes_driver_when_connectivity_fails(monkeypatch):
    # pylint: disable=protected-access
    """Close the driver and propagate connectivity errors."""
    settings = MagicMock()
    settings.neo4j_database = "neo4j"
    settings.neo4j_uri = "neo4j+s://example.databases.neo4j.io"
    settings.neo4j_username = "neo4j"
    settings.neo4j_password.get_secret_value.return_value = "test-password"

    driver = MagicMock()
    error = RuntimeError("Neo4j unavailable")
    driver.verify_connectivity.side_effect = error

    monkeypatch.setattr("backend.neo4j.get_settings", lambda: settings)
    monkeypatch.setattr(
        "backend.neo4j.GraphDatabase.driver",
        MagicMock(return_value=driver),
    )

    with pytest.raises(RuntimeError, match="Neo4j unavailable") as exc_info:
        SessionGraphStore()

    assert exc_info.value is error
    driver.verify_connectivity.assert_called_once()
    driver.close.assert_called_once()


def test_valid_session_id():
    # pylint: disable=protected-access
    """Accept a valid UUID session identifier."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    assert SessionGraphStore._validate_session_id(session_id) == session_id


def test_invalid_session_id():
    # pylint: disable=protected-access
    """Reject a malformed session identifier."""
    with pytest.raises(ValueError, match="Invalid session ID"):
        SessionGraphStore._validate_session_id("invalid-session")


def test_add_entity_uses_session_id(graph_store):
    """Scope entity creation to the supplied session."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {
        "entity_id": "python",
        "name": "Python",
        "entity_type": "LANGUAGE",
    }
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.add_entity(
        session_id=session_id,
        entity_id="python",
        name="Python",
        entity_type="LANGUAGE",
    )

    assert result["name"] == "Python"
    query = mock_session.run.call_args.args[0]
    parameters = mock_session.run.call_args.kwargs
    assert "session_id: $session_id" in query
    assert parameters["session_id"] == session_id


def test_add_relationship_scopes_both_entities(graph_store):
    # pylint: disable=protected-access
    """Ensure both relationship endpoints belong to the session."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {"r": "relationship"}
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.add_relationship(
        session_id=session_id,
        source_entity_id="python",
        target_entity_id="programming",
        relationship_type="RELATED_TO",
    )

    assert result is True
    query = mock_session.run.call_args.args[0]
    parameters = mock_session.run.call_args.kwargs
    assert query.count("session_id: $session_id") >= 3
    assert parameters["session_id"] == session_id


def test_retrieve_subgraph_is_session_scoped(graph_store):
    # pylint: disable=protected-access
    """Retrieve graph records belonging only to the requested session."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_session.run.return_value = []
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.retrieve_subgraph(session_id)

    assert result == {"nodes": [], "relationships": []}
    query = mock_session.run.call_args.args[0]
    parameters = mock_session.run.call_args.kwargs
    assert "source:Entity {session_id: $session_id}" in query
    assert "target:Entity" in query
    assert parameters["session_id"] == session_id


def test_delete_session_uses_session_id(graph_store):
    # pylint: disable=protected-access
    """Verify session deletion scopes both transaction queries."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()

    def execute_write_side_effect(callback):
        mock_tx = MagicMock()
        mock_tx.run.return_value.single.return_value = {"node_count": 2}
        return callback(mock_tx)

    mock_session.execute_write.side_effect = execute_write_side_effect
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.delete_session(session_id)

    assert result["session_id"] == session_id
    assert result["deleted_nodes"] == 2
    mock_session.execute_write.assert_called_once()

    transaction = mock_session.execute_write.call_args.args[0]
    mock_tx = MagicMock()
    transaction(mock_tx)

    assert mock_tx.run.call_count == 2
    for call in mock_tx.run.call_args_list:
        assert "$session_id" in call.args[0]
        assert call.kwargs["session_id"] == session_id

    assert "DETACH DELETE" in mock_tx.run.call_args_list[1].args[0]


@pytest.mark.parametrize(
    "invalid_type",
    ["123INVALID", "RELATED TO", "RELATED; DELETE", "RELATED-TO", ""],
)
def test_invalid_relationship_type_rejected(graph_store, invalid_type):
    # pylint: disable=protected-access
    """Reject relationship types that are not valid identifiers."""
    with pytest.raises(ValueError, match="Invalid relationship type"):
        graph_store.add_relationship(
            session_id="3c5e7ac1-683b-4a07-b40c-90b0b8347350",
            source_entity_id="python",
            target_entity_id="programming",
            relationship_type=invalid_type,
        )


def test_write_graph_uses_one_transaction(graph_store):
    # pylint: disable=protected-access
    """Write documents, entities, links, and relationships atomically."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    documents = [{
        "document_id": "doc-1",
        "filename": "guide.pdf",
        "page_number": 1,
        "content": "Python is a programming language.",
        "file_document_id": "file-1",
    }]
    entities = [
        {
            "id": "python",
            "name": "Python",
            "type": "TECHNOLOGY",
            "description": "A programming language.",
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        },
        {
            "id": "programming",
            "name": "Programming",
            "type": "CONCEPT",
            "description": "A software development activity.",
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        },
    ]
    relationships = [{
        "source": "Python",
        "target": "Programming",
        "type": "RELATED_TO",
        "description": "Python is used for programming.",
        "provenance": {
            "document_id": "doc-1",
            "file_document_id": "file-1",
        },
    }]

    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    graph_store.write_graph(session_id, documents, entities, relationships)

    mock_session.execute_write.assert_called_once()
    assert mock_tx.run.call_count >= 5
    for call in mock_tx.run.call_args_list:
        assert "$session_id" in call.args[0]
        assert call.kwargs["session_id"] == session_id


def test_write_graph_propagates_transaction_failure(graph_store):
    # pylint: disable=protected-access
    """Propagate failed graph writes so Neo4j can roll back the transaction."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_tx.run.side_effect = [
        MagicMock(),
        RuntimeError("Simulated relationship write failure"),
    ]
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    with pytest.raises(RuntimeError, match="Simulated relationship write failure"):
        graph_store.write_graph(
            session_id,
            [{
                "document_id": "doc-1",
                "filename": "guide.pdf",
                "content": "Python is a programming language.",
            }],
            [{
                "id": "python",
                "name": "Python",
                "type": "TECHNOLOGY",
                "description": "A programming language.",
                "provenance": {"document_id": "doc-1"},
            }],
            [],
        )

    mock_session.execute_write.assert_called_once()


def test_verify_connection(graph_store):
    # pylint: disable=protected-access
    """Verify the Neo4j connection successfully."""
    assert graph_store.verify_connection() is True
    graph_store.driver.verify_connectivity.assert_called_once()


def test_create_constraints(graph_store):
    # pylint: disable=protected-access
    """Create both required session-scoped uniqueness constraints."""
    mock_session = MagicMock()
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    graph_store.create_constraints()

    assert mock_session.run.call_count == 2

    queries = [call.args[0] for call in mock_session.run.call_args_list]

    assert any(
        "CREATE CONSTRAINT session_document_unique IF NOT EXISTS" in query
        and "(d.session_id, d.document_id) IS UNIQUE" in query
        for query in queries
    )

    assert any(
        "CREATE CONSTRAINT session_entity_unique IF NOT EXISTS" in query
        and "(e.session_id, e.entity_id) IS UNIQUE" in query
        for query in queries
    )

    graph_store.driver.session.assert_called_once_with(
        database=graph_store.database
    )

def test_add_document_returns_record(graph_store):
    # pylint: disable=protected-access
    """Create a document and return its stored metadata."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {
        "document_id": "doc-1",
        "filename": "guide.pdf",
    }
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.add_document(
        session_id=session_id,
        document_id="doc-1",
        filename="guide.pdf",
        page_number=1,
        content="Python guide",
        file_document_id="file-1",
    )

    assert result == {"document_id": "doc-1", "filename": "guide.pdf"}
    assert mock_session.run.call_args.kwargs["file_document_id"] == "file-1"


def test_add_document_returns_empty_dict_when_no_record(graph_store):
    # pylint: disable=protected-access
    """Return an empty dictionary when Neo4j returns no document."""
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = None
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.add_document(
        session_id="3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        document_id="doc-1",
        filename="guide.pdf",
    )

    assert result == {}


def test_link_document_to_entity_success(graph_store):
    # pylint: disable=protected-access
    """Link a document to an entity when both records exist."""
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {"r": "mention"}
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.link_document_to_entity(
        "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "doc-1",
        "python",
    )

    assert result is True
    assert "MENTIONS" in mock_session.run.call_args.args[0]


def test_link_document_to_entity_returns_false(graph_store):
    # pylint: disable=protected-access
    """Return false when the document or entity cannot be matched."""
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = None
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.link_document_to_entity(
        "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "missing-doc",
        "missing-entity",
    )

    assert result is False


def test_add_relationship_uses_stable_identity_for_all_provenance_cases(
    graph_store,
):
    # pylint: disable=protected-access
    """Use the same identity-based MERGE strategy regardless of provenance."""
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {"r": "relationship"}
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    provenance_cases = [
        {"document_id": "doc-1", "file_document_id": "file-1"},
        {"file_document_id": "file-1"},
        {},
    ]

    for provenance in provenance_cases:
        result = graph_store.add_relationship(
            session_id="3c5e7ac1-683b-4a07-b40c-90b0b8347350",
            source_entity_id="python",
            target_entity_id="programming",
            relationship_type="RELATED_TO",
            **provenance,
        )
        assert result is True

    assert mock_session.run.call_count == 3
    for call in mock_session.run.call_args_list:
        query = call.args[0]
        assert "relation_id: $relation_id" in query
        assert "MERGE (source)-[r:RELATED_TO" in query
        assert "SET r += $properties" in query
        assert "file_document_id" in call.kwargs
        assert "document_id" in call.kwargs


def test_add_relationship_persists_custom_properties_and_evidence(graph_store):
    # pylint: disable=protected-access
    """Pass relationship-specific properties and evidence to Neo4j."""
    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = {"r": "relationship"}
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    properties = {"duration": "2023–2025", "cgpa": 8.5}

    result = graph_store.add_relationship(
        session_id="3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        source_entity_id="mca",
        target_entity_id="university",
        relationship_type="STUDIED_AT",
        description="Studied MCA at the university.",
        document_id="doc-1",
        file_document_id="file-1",
        properties=properties,
        evidence="Completed MCA from 2023 to 2025 with 8.5 CGPA.",
    )

    assert result is True
    parameters = mock_session.run.call_args.kwargs
    assert parameters["properties"] == properties
    assert parameters["evidence"] == (
        "Completed MCA from 2023 to 2025 with 8.5 CGPA."
    )
    assert parameters["document_id"] == "doc-1"
    assert parameters["file_document_id"] == "file-1"
    assert parameters["relation_id"]


def test_relationship_identity_distinguishes_different_facts():
    # pylint: disable=protected-access
    """Different facts between the same endpoints must have distinct IDs."""
    identity = SessionGraphStore._relationship_identity
    common = {
        "session_id": "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "source_entity_id": "mca",
        "target_entity_id": "university",
        "relationship_type": "STUDIED_AT",
        "document_id": "doc-1",
        "file_document_id": "file-1",
    }

    first = identity(
        **common,
        description="Studied from 2023 to 2025.",
        evidence="MCA, 2023–2025.",
        properties={"duration": "2023–2025"},
    )
    second = identity(
        **common,
        description="Graduated with 8.5 CGPA.",
        evidence="CGPA: 8.5.",
        properties={"cgpa": 8.5},
    )

    assert first != second


def test_relationship_identity_is_stable_for_exact_duplicate():
    # pylint: disable=protected-access
    """Exact duplicate facts must generate the same relationship ID."""
    identity = SessionGraphStore._relationship_identity
    arguments = {
        "session_id": "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "source_entity_id": "mca",
        "target_entity_id": "university",
        "relationship_type": "STUDIED_AT",
        "description": "Studied MCA at the university.",
        "evidence": "MCA from 2023 to 2025.",
        "document_id": "doc-1",
        "file_document_id": "file-1",
        "properties": {"duration": "2023–2025", "cgpa": 8.5},
    }

    assert identity(**arguments) == identity(**arguments)


def test_write_graph_rejects_invalid_relationship_type(graph_store):
    # pylint: disable=protected-access
    """Reject invalid relationship types before opening a transaction."""
    with pytest.raises(ValueError, match="Invalid relationship type"):
        graph_store.write_graph(
            "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
            [],
            [
                {"id": "a", "name": "Python"},
                {"id": "b", "name": "Programming"},
            ],
            [{
                "source": "Python",
                "target": "Programming",
                "type": "RELATED TO",
            }],
        )

    graph_store.driver.session.assert_not_called()


def test_write_graph_rejects_unknown_entity(graph_store):
    # pylint: disable=protected-access
    """Reject relationships referencing entities not in the graph."""
    with pytest.raises(
        ValueError,
        match="Relationship references an unknown entity",
    ):
        graph_store.write_graph(
            "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
            [],
            [{"id": "a", "name": "Python"}],
            [{
                "source": "Python",
                "target": "Unknown",
                "type": "RELATED_TO",
            }],
        )

    graph_store.driver.session.assert_not_called()


def test_write_graph_preserves_multiple_relationship_facts(graph_store):
    # pylint: disable=protected-access
    """Write distinct facts between the same pair as separate relationships."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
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
            "provenance": {"document_id": "doc-1", "file_document_id": "file-1"},
        },
        {
            "source": "MCA",
            "target": "Example University",
            "type": "STUDIED_AT",
            "description": "Graduated with 8.5 CGPA.",
            "evidence": "CGPA: 8.5.",
            "properties": {"cgpa": 8.5},
            "provenance": {"document_id": "doc-1", "file_document_id": "file-1"},
        },
        {
            "source": "MCA",
            "target": "Example University",
            "type": "AFFILIATED_WITH",
            "description": "The institution is affiliated.",
            "evidence": "Affiliated institution.",
            "properties": {},
            "provenance": {"document_id": "doc-1", "file_document_id": "file-1"},
        },
    ]

    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    graph_store.write_graph(session_id, [], entities, relationships)

    relationship_calls = [
        call for call in mock_tx.run.call_args_list
        if "relation_id: $relation_id" in call.args[0]
    ]

    assert len(relationship_calls) == 3
    relation_ids = {
        call.kwargs["relation_id"] for call in relationship_calls
    }
    assert len(relation_ids) == 3

    assert relationship_calls[0].kwargs["properties"] == {
        "duration": "2023–2025"
    }
    assert relationship_calls[1].kwargs["properties"] == {"cgpa": 8.5}
    assert relationship_calls[2].kwargs["properties"] == {}


def test_write_graph_relationship_provenance_is_preserved(graph_store):
    # pylint: disable=protected-access
    """Persist provenance fields without changing the relationship identity strategy."""
    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    entities = [
        {
            "id": "python",
            "name": "Python",
            "provenance": {"document_id": "doc-1"},
        },
        {
            "id": "programming",
            "name": "Programming",
            "provenance": {"document_id": "doc-1"},
        },
    ]
    relationships = [
        {
            "source": "Python",
            "target": "Programming",
            "type": "RELATED_TO",
            "provenance": {
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        },
        {
            "source": "Python",
            "target": "Programming",
            "type": "USED_FOR",
            "provenance": {"file_document_id": "file-1"},
        },
        {
            "source": "Python",
            "target": "Programming",
            "type": "RELATED",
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
    assert relationship_calls[0].kwargs["document_id"] == "doc-1"
    assert relationship_calls[0].kwargs["file_document_id"] == "file-1"
    assert relationship_calls[1].kwargs["document_id"] is None
    assert relationship_calls[1].kwargs["file_document_id"] == "file-1"
    assert relationship_calls[2].kwargs["document_id"] is None
    assert relationship_calls[2].kwargs["file_document_id"] is None


def test_retrieve_subgraph_rejects_invalid_limit(graph_store):
    # pylint: disable=protected-access
    """Reject limits outside the supported range and boolean limits."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    for invalid_limit in (0, 501, -1, True, 1.5):
        with pytest.raises(ValueError, match="limit must be between 1 and 500"):
            graph_store.retrieve_subgraph(session_id, limit=invalid_limit)

    graph_store.driver.session.assert_not_called()


def test_delete_document_uses_one_session_scoped_transaction(graph_store):
    # pylint: disable=protected-access
    """Delete document data and orphan entities atomically."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_tx.run.return_value.single.side_effect = [
        {"document_count": 2},
        {"orphan_count": 3},
    ]
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.delete_document(session_id, "file-1")

    assert result == {
        "deleted_documents": 2,
        "deleted_orphan_entities": 3,
    }
    mock_session.execute_write.assert_called_once()
    assert mock_tx.run.call_count == 6

    for call in mock_tx.run.call_args_list:
        assert "$session_id" in call.args[0]
        assert call.kwargs["session_id"] == session_id

    assert mock_tx.run.call_args_list[0].kwargs["file_document_id"] == "file-1"
    assert "DETACH DELETE d" in mock_tx.run.call_args_list[2].args[0]
    assert "DETACH DELETE e" in mock_tx.run.call_args_list[5].args[0]


def test_find_entities_rejects_non_string_query(graph_store):
    # pylint: disable=protected-access
    """Reject query text that is not a string."""
    with pytest.raises(TypeError, match="query_text must be a string"):
        graph_store.find_entities(
            "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
            None,
        )


def test_find_entities_returns_empty_for_no_search_terms(graph_store):
    # pylint: disable=protected-access
    """Avoid a database query when the input contains no valid terms."""
    result = graph_store.find_entities(
        "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "a b !!",
    )
    assert result == []
    graph_store.driver.session.assert_not_called()


def test_find_entities_returns_matching_ids(graph_store):
    # pylint: disable=protected-access
    """Return entity IDs from the Neo4j search results."""
    mock_session = MagicMock()
    mock_session.run.return_value = [
        {"entity_id": "python"},
        {"entity_id": "programming"},
        {"entity_id": None},
    ]
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.find_entities(
        "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
        "Python programming",
    )

    assert result == ["python", "programming"]
    assert mock_session.run.call_args.kwargs["terms"] == [
        "python",
        "programming",
    ]


def test_close_closes_owned_driver():
    # pylint: disable=protected-access
    """Close the driver when the graph store owns it."""
    store = SessionGraphStore.__new__(SessionGraphStore)
    store.driver = MagicMock()
    store._owns_driver = True
    store._closed = False

    store.close()

    store.driver.close.assert_called_once()
    assert store._closed is True


def test_close_does_not_close_injected_driver(graph_store):
    # pylint: disable=protected-access
    """Do not close a driver supplied by another component."""
    graph_store._owns_driver = False
    graph_store._closed = False

    graph_store.close()

    graph_store.driver.close.assert_not_called()
    assert graph_store._closed is True


def test_close_is_idempotent(graph_store):
    # pylint: disable=protected-access
    """Avoid closing the driver more than once."""
    graph_store._owns_driver = True
    graph_store._closed = False

    graph_store.close()
    graph_store.close()

    graph_store.driver.close.assert_called_once()


def test_context_manager_closes_store(graph_store):
    # pylint: disable=protected-access
    """Close the graph store when leaving a context manager."""
    graph_store._closed = False

    with graph_store as entered_store:
        assert entered_store is graph_store

    assert graph_store._closed is True
    graph_store.driver.close.assert_not_called()


def test_closed_store_rejects_operations(graph_store):
    # pylint: disable=protected-access
    """Reject database operations after closing the store."""
    graph_store._closed = True

    with pytest.raises(RuntimeError, match="SessionGraphStore is closed"):
        graph_store.verify_connection()

    graph_store.driver.verify_connectivity.assert_not_called()


def test_delete_document_returns_zero_when_counts_are_missing(graph_store):
    # pylint: disable=protected-access
    """Return zero counts when Neo4j produces no count records."""
    session_id = "3c5e7ac1-683b-4a07-b40c-90b0b8347350"
    mock_session = MagicMock()
    mock_tx = MagicMock()
    mock_tx.run.return_value.single.return_value = None
    mock_session.execute_write.side_effect = lambda callback: callback(mock_tx)
    graph_store.driver.session.return_value.__enter__.return_value = mock_session

    result = graph_store.delete_document(session_id, "file-1")

    assert result == {
        "deleted_documents": 0,
        "deleted_orphan_entities": 0,
    }
    mock_session.execute_write.assert_called_once()
    assert mock_tx.run.call_count == 6


@pytest.mark.parametrize("file_document_id", ["", None, 123, [], {}])
def test_delete_document_rejects_invalid_file_document_id(
    graph_store,
    file_document_id,
):
    # pylint: disable=protected-access
    """Reject invalid uploaded document identifiers."""
    with pytest.raises(
        ValueError,
        match="file_document_id must be a non-empty string",
    ):
        graph_store.delete_document(
            "3c5e7ac1-683b-4a07-b40c-90b0b8347350",
            file_document_id,
        )

    graph_store.driver.session.assert_not_called()
