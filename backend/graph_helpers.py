
"""Helpers for building local knowledge graph responses."""

from backend.graph_validation import _normalize_entity_name


def build_local_graph(
    entities: list[dict],
    relationships: list[dict],
    entity_ids: dict,
) -> dict:
    """Build a graph response with accurate local provenance."""
    normalized_entity_ids = {
        _normalize_entity_name(name): entity_id
        for name, entity_id in entity_ids.items()
    }

    return {
        "nodes": [
            {
                "id": entity["id"],
                "name": entity["name"],
                "type": entity["type"],
                "documents": [entity["provenance"]["document_id"]],
                "properties": entity.get("properties", {}),
            }
            for entity in entities
        ],
        "relationships": [
            {
                "source": normalized_entity_ids[
                    _normalize_entity_name(relationship["source"])
                ],
                "target": normalized_entity_ids[
                    _normalize_entity_name(relationship["target"])
                ],
                "type": relationship["type"],
                "description": relationship["description"],
                "documents": [
                    relationship["provenance"]["document_id"]
                ],
                "document_id": relationship["provenance"]["document_id"],
                "file_document_id": relationship["provenance"].get(
                    "file_document_id"
                ),
            }
            for relationship in relationships
        ],
    }
