
"""Validation helpers for evidence-grounded knowledge graph extraction."""

import hashlib
import json
import logging
import math
import re
import unicodedata

import tiktoken
from langchain_core.documents import Document

from backend.prompts import GRAPH_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)

GRAPH_TOKEN_ENCODING = tiktoken.get_encoding("o200k_base")

MAX_GRAPH_ENTITIES = 12
MAX_GRAPH_RELATIONSHIPS = 15
MAX_ENTITY_NAME_LENGTH = 200
MAX_ENTITY_TYPE_LENGTH = 50
MAX_RELATIONSHIP_TYPE_LENGTH = 80
MAX_DESCRIPTION_LENGTH = 500
MAX_EVIDENCE_LENGTH = 500

RESERVED_ENTITY_PROPERTIES = {
    "id",
    "name",
    "type",
    "entity_id",
    "entity_type",
    "session_id",
    "description",
    "provenance",
    "documents",
    "updated_at",
    "created_at",
}

RESERVED_RELATIONSHIP_PROPERTIES = {
    "id",
    "relation_id",
    "source",
    "target",
    "type",
    "relationship_type",
    "session_id",
    "document_id",
    "file_document_id",
    "description",
    "evidence",
    "provenance",
    "documents",
    "updated_at",
    "created_at",
}

# Enforce semantic direction for recognized relationship types.
# Custom relationship types remain unrestricted.
RELATIONSHIP_DIRECTION_RULES = {
    "STUDIED_AT": ("DEGREE", {"INSTITUTION"}),
    "ISSUED_BY": ("CERTIFICATE", {"ORGANIZATION"}),
    "WORKED_AT": ("PERSON", {"ORGANIZATION", "COMPANY"}),
    "USES_TECHNOLOGY": ("PROJECT", {"TECHNOLOGY"}),
}


def _normalize_entity_label(value: str) -> str:
    """Normalize equivalent Unicode dashes and whitespace in entity names."""
    normalized = unicodedata.normalize("NFKC", value)
    normalized = "".join(
        "-"
        if unicodedata.category(character) == "Pd"
        or character == "\u2212"
        else character
        for character in normalized
    )
    return " ".join(normalized.split())


def _normalize_entity_name(value: str) -> str:
    """Create a consistent comparison key for entity names."""
    return _normalize_entity_label(value).casefold()


def _entity_id(name: str) -> str:
    """Create a stable identifier using canonical entity-name normalization."""
    normalized = _normalize_entity_name(name)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _clean_string(value, max_length: int = 500) -> str:
    """Return a trimmed, bounded string or an empty string."""
    if not isinstance(value, str):
        return ""

    return value.strip()[:max_length]


def _clean_evidence(value) -> str:
    """Validate evidence length without silently truncating its contents."""
    if not isinstance(value, str):
        return ""

    evidence = value.strip()

    if len(evidence) > MAX_EVIDENCE_LENGTH:
        raise ValueError(
            f"Evidence exceeds the maximum length of "
            f"{MAX_EVIDENCE_LENGTH} characters."
        )

    return evidence


def _normalize_evidence(value: str) -> str:
    """Normalize Unicode dashes, whitespace, and PDF line-break hyphenation."""
    normalized = unicodedata.normalize("NFKC", value).casefold()

    normalized = "".join(
        "-"
        if unicodedata.category(character) == "Pd"
        else character
        for character in normalized
    )

    normalized = re.sub(
        r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[a-z])",
        "",
        normalized,
    )

    return " ".join(normalized.split())


def _build_evidence_diagnostics(
    documents: list[Document],
) -> list[dict]:
    """Build generic diagnostics for retrieved chunks with unmatched evidence."""
    diagnostics = []

    for document in documents:
        if not isinstance(document, Document):
            continue

        content = document.page_content or ""
        metadata = document.metadata or {}

        diagnostics.append({
            "document_id": metadata.get("document_id"),
            "file_document_id": metadata.get("file_document_id"),
            "length": len(content),
        })

    return diagnostics


def _match_graph_evidence(
    evidence: str,
    documents: list[Document],
) -> dict:
    """Find the retrieved chunk that contains an evidence excerpt."""
    quote = _clean_evidence(evidence)
    normalized_quote = _normalize_evidence(quote)

    joined_quote = re.sub(
        r"(?<=[a-z])-(?=[a-z])",
        "",
        normalized_quote,
    )

    if not normalized_quote:
        raise ValueError("Graph facts must include non-empty evidence.")

    for document in documents:
        if not isinstance(document, Document):
            continue

        normalized_content = _normalize_evidence(
            document.page_content or ""
        )

        if (
            normalized_quote not in normalized_content
            and joined_quote not in normalized_content
        ):
            continue

        metadata = document.metadata or {}
        document_id = metadata.get("document_id")

        if not document_id:
            raise ValueError(
                "Evidence matched a document without a document_id."
            )

        file_document_id = metadata.get("file_document_id")

        return {
            "document_id": str(document_id),
            "file_document_id": (
                str(file_document_id) if file_document_id else None
            ),
        }

    diagnostics = _build_evidence_diagnostics(documents)

    raise ValueError(
        "Graph evidence was not found in any retrieved document chunk. "
        f"Unmatched evidence: {quote!r}. "
        f"Retrieved document diagnostics: {diagnostics!r}"
    )


def _is_valid_property_scalar(value) -> bool:
    """Check whether a value is a supported JSON property scalar."""
    return (
        isinstance(value, (bool, int, str))
        or (
            isinstance(value, float)
            and math.isfinite(value)
        )
    )


def _validate_property_value(
    key: str,
    value,
    property_owner: str = "Entity",
):
    """Validate and return a JSON-compatible property value."""
    if isinstance(value, list):
        is_valid = all(
            _is_valid_property_scalar(element)
            for element in value
        )
    else:
        is_valid = _is_valid_property_scalar(value)

    if not is_valid:
        raise ValueError(
            f"{property_owner} property {key!r} "
            "has an unsupported value."
        )

    return value


def _validate_property_evidence(
    key: str,
    evidence_value,
    documents: list[Document],
    property_owner: str = "Entity",
) -> None:
    """Validate the supporting evidence for a graph property."""
    evidence = _clean_evidence(evidence_value)

    if not evidence:
        raise ValueError(
            f"{property_owner} property {key!r} "
            "has no supporting evidence."
        )

    _match_graph_evidence(evidence, documents)


def _validate_properties(
    item: dict,
    documents: list[Document],
    reserved_properties: set,
    property_owner: str,
) -> dict:
    """Validate graph properties and their supporting source evidence."""
    has_properties = "properties" in item
    has_evidence = "property_evidence" in item

    if has_properties != has_evidence:
        raise ValueError(
            f"{property_owner} properties and property_evidence "
            "must be provided together."
        )

    if not has_properties:
        return {}

    raw_properties = item["properties"]
    property_evidence = item["property_evidence"]

    if not isinstance(raw_properties, dict):
        raise ValueError(
            f"{property_owner} properties must be a JSON object."
        )

    if not isinstance(property_evidence, dict):
        raise ValueError(
            f"{property_owner} property_evidence must be a JSON object."
        )

    if raw_properties.keys() != property_evidence.keys():
        raise ValueError(
            f"{property_owner} property and property_evidence "
            "keys must match exactly."
        )

    properties = {}

    for key, value in raw_properties.items():
        if not isinstance(key, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]*",
            key,
        ):
            raise ValueError(
                f"{property_owner} property has an invalid key."
            )

        validated_value = _validate_property_value(
            key,
            value,
            property_owner,
        )

        _validate_property_evidence(
            key,
            property_evidence[key],
            documents,
            property_owner,
        )

        if key in reserved_properties:
            continue

        properties[key] = validated_value

    return properties


def _validate_entity_properties(
    item: dict,
    documents: list[Document],
) -> dict:
    """Validate entity properties and their supporting source evidence."""
    return _validate_properties(
        item,
        documents,
        RESERVED_ENTITY_PROPERTIES,
        "Entity",
    )


def _validate_relationship_properties(
    item: dict,
    documents: list[Document],
) -> dict:
    """Validate relationship properties and their supporting evidence."""
    return _validate_properties(
        item,
        documents,
        RESERVED_RELATIONSHIP_PROPERTIES,
        "Relationship",
    )


def _validate_graph_entities(
    raw_entities: list,
    documents: list[Document],
) -> tuple:
    """Validate entities and attach their verified document provenance."""
    if not isinstance(raw_entities, list):
        raise ValueError("Graph entities must be a list.")

    if len(raw_entities) > MAX_GRAPH_ENTITIES:
        raise ValueError(
            f"Graph extraction returned {len(raw_entities)} entities; "
            f"the maximum allowed is {MAX_GRAPH_ENTITIES}."
        )

    entities = []
    entity_names = set()

    for item in raw_entities:
        if not isinstance(item, dict):
            raise ValueError("Every graph entity must be a JSON object.")

        name = _normalize_entity_label(
            _clean_string(item.get("name"), MAX_ENTITY_NAME_LENGTH)
        )
        entity_type = _clean_string(
            item.get("type"),
            MAX_ENTITY_TYPE_LENGTH,
        )
        entity_type = re.sub(r"[\s-]+", "_", entity_type.upper())
        description = _clean_string(
            item.get("description"),
            MAX_DESCRIPTION_LENGTH,
        )
        evidence = _clean_evidence(item.get("evidence"))

        if not name or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9 ._'()/&+-:]*",
            name,
        ):
            raise ValueError("Graph entity has an invalid name.")

        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", entity_type):
            raise ValueError("Graph entity has an invalid type.")

        if not description:
            raise ValueError("Graph entity must include a description.")

        if not evidence:
            raise ValueError("Graph entity must include supporting evidence.")

        normalized_name = _normalize_entity_name(name)

        if normalized_name in entity_names:
            continue

        provenance = _match_graph_evidence(evidence, documents)
        properties = _validate_entity_properties(item, documents)

        entity = {
            "name": name,
            "type": entity_type,
            "description": description,
            "evidence": evidence,
            "provenance": provenance,
            "properties": properties,
            "id": _entity_id(name),
        }

        entities.append(entity)

        # Register only successfully validated entities.
        entity_names.add(normalized_name)

    return entities, entity_names


def _relationship_deduplication_key(
    source: str,
    target: str,
    relationship_type: str,
    evidence: str,
    properties: dict,
) -> tuple:
    """Identify duplicate relationship facts without merging distinct facts."""
    normalized_properties = json.dumps(
        properties,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return (
        _normalize_entity_name(source),
        _normalize_entity_name(target),
        relationship_type,
        _normalize_evidence(evidence),
        normalized_properties,
    )


def _validate_relationship_direction(
    source: str,
    target: str,
    relationship_type: str,
    entity_types: dict,
) -> None:
    """Enforce semantic direction for recognized domain relationships."""
    rule = RELATIONSHIP_DIRECTION_RULES.get(relationship_type)

    if rule is None:
        return

    expected_source, expected_targets = rule

    source_type = entity_types.get(_normalize_entity_name(source))
    target_type = entity_types.get(_normalize_entity_name(target))

    if (
        source_type == expected_source
        and target_type in expected_targets
    ):
        return

    expected_target_text = " or ".join(sorted(expected_targets))

    if (
        source_type in expected_targets
        and target_type == expected_source
    ):
        raise ValueError(
            f"Relationship {relationship_type} has reversed direction. "
            f"Expected {expected_source} → {relationship_type} → "
            f"{expected_target_text}, but received "
            f"{source_type} → {relationship_type} → {target_type}."
        )

    raise ValueError(
        f"Invalid entity types for {relationship_type}. "
        f"Expected {expected_source} → {relationship_type} → "
        f"{expected_target_text}, but received "
        f"{source_type} → {relationship_type} → {target_type}."
    )


def _validate_relationship_item(
    item: dict,
    entity_name_lookup: dict,
    documents: list[Document],
    entity_types: dict | None = None,
) -> dict:
    """Validate one relationship and resolve its canonical entity endpoints."""
    if not isinstance(item, dict):
        raise ValueError(
            "Every graph relationship must be a JSON object."
        )

    source = _normalize_entity_label(
        _clean_string(item.get("source"), MAX_ENTITY_NAME_LENGTH)
    )
    target = _normalize_entity_label(
        _clean_string(item.get("target"), MAX_ENTITY_NAME_LENGTH)
    )

    if not source or not target:
        raise ValueError(
            "Graph relationship must include source and target."
        )

    normalized_source = _normalize_entity_name(source)
    normalized_target = _normalize_entity_name(target)

    if (
        normalized_source not in entity_name_lookup
        or normalized_target not in entity_name_lookup
    ):
        raise ValueError(
            "Graph relationship references an unknown entity."
        )

    # Resolve endpoints to the exact names stored in the entity nodes.
    source = entity_name_lookup[normalized_source]
    target = entity_name_lookup[normalized_target]

    relationship_type = _clean_string(
        item.get("type"),
        MAX_RELATIONSHIP_TYPE_LENGTH,
    )
    relationship_type = re.sub(
        r"[\s-]+",
        "_",
        relationship_type.upper(),
    )

    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", relationship_type):
        raise ValueError("Graph relationship has an invalid type.")

    if entity_types is not None:
        _validate_relationship_direction(
            source,
            target,
            relationship_type,
            entity_types,
        )

    description = _clean_string(
        item.get("description"),
        MAX_DESCRIPTION_LENGTH,
    )
    evidence = _clean_evidence(item.get("evidence"))

    if not description:
        raise ValueError(
            "Graph relationship must include a description."
        )

    if not evidence:
        raise ValueError(
            "Graph relationship must include supporting evidence."
        )

    properties = _validate_relationship_properties(item, documents)
    provenance = _match_graph_evidence(evidence, documents)

    relationship = {
        "source": source,
        "target": target,
        "type": relationship_type,
        "description": description,
        "evidence": evidence,
        "provenance": provenance,
    }

    if properties:
        relationship["properties"] = properties

    return relationship


def _has_unknown_relationship_endpoint(
    item: dict,
    entity_name_lookup: dict,
) -> bool:
    """Check whether a relationship references an unextracted entity."""
    if not isinstance(item, dict):
        return False

    source = _normalize_entity_label(
        _clean_string(item.get("source"), MAX_ENTITY_NAME_LENGTH)
    )
    target = _normalize_entity_label(
        _clean_string(item.get("target"), MAX_ENTITY_NAME_LENGTH)
    )

    # Let the normal validator reject missing or malformed endpoints.
    if not source or not target:
        return False

    return (
        _normalize_entity_name(source) not in entity_name_lookup
        or _normalize_entity_name(target) not in entity_name_lookup
    )


def _validate_graph_relationships(
    raw_relationships: list,
    entity_names: set | dict,
    documents: list[Document],
    entity_types: dict | None = None,
) -> list:
    """Validate relationships, skipping only unknown entity endpoints."""
    if not isinstance(raw_relationships, list):
        raise ValueError("Graph relationships must be a list.")

    if len(raw_relationships) > MAX_GRAPH_RELATIONSHIPS:
        raise ValueError(
            f"Graph extraction returned {len(raw_relationships)} "
            f"relationships; the maximum allowed is "
            f"{MAX_GRAPH_RELATIONSHIPS}."
        )

    if isinstance(entity_names, dict):
        entity_name_lookup = entity_names
    else:
        entity_name_lookup = {
            _normalize_entity_name(name): name
            for name in entity_names
        }

    relationships = []
    seen_relationships = set()

    for item in raw_relationships:
        if _has_unknown_relationship_endpoint(
            item,
            entity_name_lookup,
        ):
            logger.warning(
                "Skipping graph relationship with an unknown entity "
                "endpoint: source=%r, target=%r.",
                item.get("source"),
                item.get("target"),
            )
            continue

        relationship = _validate_relationship_item(
            item,
            entity_name_lookup,
            documents,
            entity_types,
        )

        key = _relationship_deduplication_key(
            relationship["source"],
            relationship["target"],
            relationship["type"],
            relationship["evidence"],
            relationship.get("properties", {}),
        )

        if key in seen_relationships:
            continue

        relationships.append(relationship)
        seen_relationships.add(key)

    return relationships


def validate_graph_payload(
    payload: dict,
    documents: list[Document],
) -> tuple:
    """Validate the complete graph payload before any graph writes."""
    if not isinstance(payload, dict):
        raise ValueError("Graph extraction must return a JSON object.")

    if "entities" not in payload or "relationships" not in payload:
        raise ValueError(
            "Graph payload must contain entities and relationships."
        )

    entities, _ = _validate_graph_entities(
        payload["entities"],
        documents,
    )

    # Build normalized-name mappings for canonical entity names and types.
    canonical_entity_names = {
        _normalize_entity_name(entity["name"]): entity["name"]
        for entity in entities
    }

    canonical_entity_types = {
        _normalize_entity_name(entity["name"]): entity["type"]
        for entity in entities
    }

    relationships = _validate_graph_relationships(
        payload["relationships"],
        canonical_entity_names,
        documents,
        canonical_entity_types,
    )

    return entities, relationships


def build_graph_context(graph_data: dict) -> str:
    """Convert question-specific graph data into readable context."""
    graph_parts = []

    for node in graph_data.get("nodes", []):
        entity_text = (
            f"Entity: {node.get('name', '')} "
            f"(type: {node.get('type', 'UNKNOWN')})"
        )

        properties = node.get("properties") or {}

        if properties:
            entity_text += (
                f". Properties: "
                f"{json.dumps(properties, ensure_ascii=False)}"
            )

        graph_parts.append(entity_text)

    for relationship in graph_data.get("relationships", []):
        relationship_text = (
            f"Relationship: {relationship.get('source')} "
            f"-[{relationship.get('type')}]-> "
            f"{relationship.get('target')}. "
            f"{relationship.get('description', '')}"
        )

        properties = relationship.get("properties") or {}

        if properties:
            relationship_text += (
                f" Relationship properties: "
                f"{json.dumps(properties, ensure_ascii=False)}"
            )

        graph_parts.append(relationship_text)

    return "\n".join(graph_parts)


def count_graph_prompt_tokens(
    question: str,
    answer: str,
    context: str,
) -> int:
    """Estimate tokens in the complete formatted graph prompt."""
    formatted_prompt = GRAPH_EXTRACTION_PROMPT.format_prompt(
        question=question,
        answer=answer,
        context=context,
    ).to_string()

    return len(
        GRAPH_TOKEN_ENCODING.encode(
            formatted_prompt,
            disallowed_special=(),
        )
    )
