
"""Session-isolated Neo4j graph storage and retrieval."""

import hashlib
import json
import logging
import re
from uuid import UUID

from neo4j import GraphDatabase

from backend.config import get_settings
from backend.graph_validation import (
    RESERVED_ENTITY_PROPERTIES,
    RESERVED_RELATIONSHIP_PROPERTIES,
    _normalize_entity_name,
)

logger = logging.getLogger(__name__)

# These fields belong to the graph storage layer and must never be supplied
# or overwritten through custom relationship properties.
_RESERVED_RELATIONSHIP_METADATA = frozenset({
    "session_id",
    "relation_id",
    "description",
    "evidence",
    "document_id",
    "file_document_id",
    "updated_at",
})


class SessionGraphStore:
    # pylint: disable=protected-access
    """Manage session-owned knowledge graphs in Neo4j AuraDB."""

    def __init__(self, driver=None) -> None:
        settings = get_settings()

        self.database = settings.neo4j_database
        self._owns_driver = driver is None
        self._closed = False

        if driver is not None:
            self.driver = driver
        else:
            self.driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(
                    settings.neo4j_username,
                    settings.neo4j_password.get_secret_value(),
                ),
            )

            try:
                self.driver.verify_connectivity()
            except Exception:
                self.driver.close()
                self._closed = True
                raise

            logger.info("Connected to Neo4j successfully.")

    def _ensure_open(self) -> None:
        """Reject operations after the store has been closed."""
        if getattr(self, "_closed", False):
            raise RuntimeError("SessionGraphStore is closed.")

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        try:
            return str(UUID(session_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid session ID") from exc

    @staticmethod
    def _document_metadata(document: dict) -> dict:
        """Return the document provenance fields exposed to the frontend."""
        return {
            "document_id": document.get("document_id"),
            "filename": document.get("filename"),
            "page_number": document.get("page_number"),
        }

    @classmethod
    def _clean_entity_properties(cls, properties: dict | None) -> dict:
        """Remove reserved fields before storing custom entity properties."""
        if not isinstance(properties, dict):
            return {}

        return {
            key: value
            for key, value in properties.items()
            if isinstance(key, str)
            and key.casefold() not in RESERVED_ENTITY_PROPERTIES
        }

    @classmethod
    def _clean_relationship_properties(
        cls,
        properties: dict | None,
    ) -> dict:
        """Remove reserved fields before storing custom relationship properties."""
        if not isinstance(properties, dict):
            return {}

        reserved = (
            RESERVED_RELATIONSHIP_PROPERTIES
            | _RESERVED_RELATIONSHIP_METADATA
        )

        return {
            key: value
            for key, value in properties.items()
            if isinstance(key, str)
            and key.casefold() not in reserved
        }

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    @staticmethod
    def _relationship_identity(
        session_id: str,
        source_entity_id: str,
        target_entity_id: str,
        relationship_type: str,
        description: str = "",
        evidence: str = "",
        document_id: str | None = None,
        file_document_id: str | None = None,
        properties: dict | None = None,
    ) -> str:
        """Create a stable identity for one distinct relationship fact."""
        identity_data = {
            "session_id": session_id,
            "source_entity_id": source_entity_id,
            "target_entity_id": target_entity_id,
            "relationship_type": relationship_type.upper(),
            "description": description,
            "evidence": evidence,
            "document_id": document_id,
            "file_document_id": file_document_id,
            "properties": properties or {},
        }

        serialized = json.dumps(
            identity_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _validate_relationship_type(relationship_type: str) -> str:
        """Validate a relationship type before using it in Cypher."""
        if not isinstance(relationship_type, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*",
            relationship_type,
        ):
            raise ValueError("Invalid relationship type")

        return relationship_type.upper()

    @staticmethod
    def _relationship_property_mapping(relationship):
        """Return a plain dictionary containing relationship properties."""
        properties = getattr(relationship, "_properties", None)

        if isinstance(properties, dict):
            return properties.copy()

        # Support iterators that yield (key, value) pairs.
        try:
            entries = list(iter(relationship))
            if entries and all(
                isinstance(entry, tuple) and len(entry) == 2
                for entry in entries
            ):
                return dict(entries)
        except (TypeError, ValueError):
            pass

        # Neo4j relationships expose their properties through items().
        try:
            return dict(relationship.items())
        except (AttributeError, TypeError, ValueError):
            return {}

    def verify_connection(self) -> bool:
        """Verify that the Neo4j database connection is available."""
        self._ensure_open()
        self.driver.verify_connectivity()
        return True

    def create_constraints(self) -> None:
        """Create composite uniqueness constraints for session-scoped graph nodes."""
        self._ensure_open()

        queries = [
            """
            CREATE CONSTRAINT session_document_unique IF NOT EXISTS
            FOR (d:Document)
            REQUIRE (d.session_id, d.document_id) IS UNIQUE
            """,
            """
            CREATE CONSTRAINT session_entity_unique IF NOT EXISTS
            FOR (e:Entity)
            REQUIRE (e.session_id, e.entity_id) IS UNIQUE
            """,
        ]

        with self.driver.session(database=self.database) as session:
            for query in queries:
                session.run(query).consume()

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def add_document(
        self,
        session_id: str,
        document_id: str,
        filename: str,
        page_number: int | None = None,
        content: str = "",
        file_document_id: str | None = None,
    ) -> dict:
        """Create or update a session-owned document node."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        query = """
        MERGE (d:Document {
            session_id: $session_id,
            document_id: $document_id
        })
        SET d.filename = $filename,
            d.page_number = $page_number,
            d.content = $content,
            d.file_document_id = $file_document_id,
            d.updated_at = datetime()
        RETURN d.document_id AS document_id,
               d.filename AS filename
        """

        with self.driver.session(database=self.database) as session:
            record = session.run(
                query,
                session_id=session_id,
                document_id=document_id,
                filename=filename,
                page_number=page_number,
                content=content,
                file_document_id=file_document_id,
            ).single()

        return dict(record) if record else {}

    def add_entity(
        self,
        session_id: str,
        entity_id: str,
        name: str,
        entity_type: str = "UNKNOWN",
        description: str = "",
        properties: dict | None = None,
    ) -> dict:
        """Create or update an entity belonging to a session."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        properties = self._clean_entity_properties(properties)

        query = """
        MERGE (e:Entity {
            session_id: $session_id,
            entity_id: $entity_id
        })
        SET e += $properties
        SET e.name = $name,
            e.entity_type = $entity_type,
            e.description = $description,
            e.updated_at = datetime()
        RETURN e.entity_id AS entity_id,
               e.name AS name,
               e.entity_type AS entity_type
        """

        with self.driver.session(database=self.database) as session:
            record = session.run(
                query,
                session_id=session_id,
                entity_id=entity_id,
                name=name,
                entity_type=entity_type,
                description=description,
                properties=properties,
            ).single()

        return dict(record) if record else {}

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def add_relationship(
        self,
        session_id: str,
        source_entity_id: str,
        target_entity_id: str,
        relationship_type: str,
        description: str = "",
        file_document_id: str | None = None,
        document_id: str | None = None,
        properties: dict | None = None,
        evidence: str = "",
    ) -> bool:
        """Create a distinct relationship with properties and provenance."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        relationship_type = self._validate_relationship_type(
            relationship_type
        )
        properties = self._clean_relationship_properties(properties)

        relation_id = self._relationship_identity(
            session_id=session_id,
            source_entity_id=source_entity_id,
            target_entity_id=target_entity_id,
            relationship_type=relationship_type,
            description=description,
            evidence=evidence,
            document_id=document_id,
            file_document_id=file_document_id,
            properties=properties,
        )

        query = f"""
        MATCH (source:Entity {{
            session_id: $session_id,
            entity_id: $source_id
        }})
        MATCH (target:Entity {{
            session_id: $session_id,
            entity_id: $target_id
        }})
        MERGE (source)-[r:{relationship_type} {{
            session_id: $session_id,
            relation_id: $relation_id
        }}]->(target)
        SET r += $properties
        SET r.description = $description,
            r.evidence = $evidence,
            r.document_id = $document_id,
            r.file_document_id = $file_document_id,
            r.updated_at = datetime()
        RETURN r
        """

        with self.driver.session(database=self.database) as session:
            record = session.run(
                query,
                session_id=session_id,
                source_id=source_entity_id,
                target_id=target_entity_id,
                relation_id=relation_id,
                description=description,
                evidence=evidence,
                document_id=document_id,
                file_document_id=file_document_id,
                properties=properties,
            ).single()

        return record is not None

    def link_document_to_entity(
        self,
        session_id: str,
        document_id: str,
        entity_id: str,
    ) -> bool:
        """Link an individual document chunk to an extracted entity."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        query = """
        MATCH (d:Document {
            session_id: $session_id,
            document_id: $document_id
        })
        MATCH (e:Entity {
            session_id: $session_id,
            entity_id: $entity_id
        })
        MERGE (d)-[r:MENTIONS {
            session_id: $session_id
        }]->(e)
        RETURN r
        """

        with self.driver.session(database=self.database) as session:
            record = session.run(
                query,
                session_id=session_id,
                document_id=document_id,
                entity_id=entity_id,
            ).single()

        return record is not None

    # pylint: disable=too-many-locals
    def write_graph(
        self,
        session_id: str,
        documents: list[dict],
        entities: list[dict],
        relationships: list[dict],
    ) -> None:
        """Write an entire extracted graph in one atomic transaction."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        entity_ids = {
            _normalize_entity_name(entity["name"]): entity["id"]
            for entity in entities
        }

        prepared_relationships = []

        # Validate and prepare every relationship before opening a transaction.
        for relationship in relationships:
            relationship_type = self._validate_relationship_type(
                relationship.get("type")
            )

            source_name = _normalize_entity_name(relationship["source"])
            target_name = _normalize_entity_name(relationship["target"])

            if source_name not in entity_ids or target_name not in entity_ids:
                raise ValueError("Relationship references an unknown entity")

            provenance = relationship.get("provenance") or {}

            properties = self._clean_relationship_properties(
                relationship.get("properties")
            )
            description = relationship.get("description", "")
            evidence = relationship.get("evidence", "")
            document_id = provenance.get("document_id")
            file_document_id = provenance.get("file_document_id")

            source_id = entity_ids[source_name]
            target_id = entity_ids[target_name]

            relation_id = self._relationship_identity(
                session_id=session_id,
                source_entity_id=source_id,
                target_entity_id=target_id,
                relationship_type=relationship_type,
                description=description,
                evidence=evidence,
                document_id=document_id,
                file_document_id=file_document_id,
                properties=properties,
            )

            prepared_relationships.append(
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "type": relationship_type,
                    "relation_id": relation_id,
                    "description": description,
                    "evidence": evidence,
                    "document_id": document_id,
                    "file_document_id": file_document_id,
                    "properties": properties,
                }
            )

        def write_transaction(tx):
            """Execute every graph write using the same Neo4j transaction."""

            document_query = """
            MERGE (d:Document {
                session_id: $session_id,
                document_id: $document_id
            })
            SET d.filename = $filename,
                d.page_number = $page_number,
                d.content = $content,
                d.file_document_id = $file_document_id,
                d.updated_at = datetime()
            """

            entity_query = """
            MERGE (e:Entity {
                session_id: $session_id,
                entity_id: $entity_id
            })
            SET e += $properties
            SET e.name = $name,
                e.entity_type = $entity_type,
                e.description = $description,
                e.updated_at = datetime()
            """

            mention_query = """
            MATCH (d:Document {
                session_id: $session_id,
                document_id: $document_id
            })
            MATCH (e:Entity {
                session_id: $session_id,
                entity_id: $entity_id
            })
            MERGE (d)-[r:MENTIONS {
                session_id: $session_id
            }]->(e)
            """

            for document in documents:
                tx.run(
                    document_query,
                    session_id=session_id,
                    document_id=document["document_id"],
                    filename=document.get("filename", "Unknown source"),
                    page_number=document.get("page_number"),
                    content=document.get("content", ""),
                    file_document_id=document.get("file_document_id"),
                ).consume()

            for entity in entities:
                tx.run(
                    entity_query,
                    session_id=session_id,
                    entity_id=entity["id"],
                    name=entity["name"],
                    entity_type=entity.get("type", "UNKNOWN"),
                    description=entity.get("description", ""),
                    properties=self._clean_entity_properties(
                        entity.get("properties")
                    ),
                ).consume()

            # Entity provenance is optional. Create MENTIONS links only
            # when the entity explicitly identifies its source document.
            for entity in entities:
                provenance = entity.get("provenance") or {}
                document_id = provenance.get("document_id")

                if not isinstance(document_id, str) or not document_id:
                    continue

                tx.run(
                    mention_query,
                    session_id=session_id,
                    document_id=document_id,
                    entity_id=entity["id"],
                ).consume()

            for relationship in prepared_relationships:
                relationship_type = relationship["type"]

                relationship_query = f"""
                MATCH (source:Entity {{
                    session_id: $session_id,
                    entity_id: $source_id
                }})
                MATCH (target:Entity {{
                    session_id: $session_id,
                    entity_id: $target_id
                }})
                MERGE (source)-[r:{relationship_type} {{
                    session_id: $session_id,
                    relation_id: $relation_id
                }}]->(target)
                SET r += $properties
                SET r.description = $description,
                    r.evidence = $evidence,
                    r.document_id = $document_id,
                    r.file_document_id = $file_document_id,
                    r.updated_at = datetime()
                """

                tx.run(
                    relationship_query,
                    session_id=session_id,
                    source_id=relationship["source_id"],
                    target_id=relationship["target_id"],
                    relation_id=relationship["relation_id"],
                    description=relationship["description"],
                    evidence=relationship["evidence"],
                    document_id=relationship["document_id"],
                    file_document_id=relationship["file_document_id"],
                    properties=relationship["properties"],
                ).consume()

        with self.driver.session(database=self.database) as session:
            session.execute_write(write_transaction)

    def delete_document(
        self,
        session_id: str,
        file_document_id: str,
    ) -> dict:
        """Delete one uploaded document and graph facts sourced from it.

        Entity nodes are retained while at least one document in the same
        session still mentions them. Relationships created by older callers
        without document provenance are left intact for compatibility.
        """
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        if not isinstance(file_document_id, str) or not file_document_id:
            raise ValueError("file_document_id must be a non-empty string.")

        def delete_document_transaction(tx):
            tx.run(
                """
                MATCH ()-[r {session_id: $session_id}]-()
                WHERE properties(r)['file_document_id'] = $file_document_id
                DELETE r
                RETURN count(r) AS deleted_relationships
                """,
                session_id=session_id,
                file_document_id=file_document_id,
            ).consume()

            document_result = tx.run(
                """
                MATCH (d:Document {session_id: $session_id})
                WHERE properties(d)['file_document_id'] = $file_document_id
                   OR d.document_id STARTS WITH $document_prefix
                RETURN count(d) AS document_count
                """,
                session_id=session_id,
                file_document_id=file_document_id,
                document_prefix=f"{file_document_id}:",
            ).single()

            tx.run(
                """
                MATCH (d:Document {session_id: $session_id})
                WHERE properties(d)['file_document_id'] = $file_document_id
                   OR d.document_id STARTS WITH $document_prefix
                DETACH DELETE d
                """,
                session_id=session_id,
                file_document_id=file_document_id,
                document_prefix=f"{file_document_id}:",
            ).consume()

            # Preserve the existing legacy relationship cleanup behavior.
            tx.run(
                """
                MATCH (source:Entity {session_id: $session_id})
                      -[r {session_id: $session_id}]-
                      (target:Entity {session_id: $session_id})
                WHERE NOT EXISTS {
                    MATCH (d:Document {session_id: $session_id})
                          -[mention_to_source]->(source)
                    WHERE type(mention_to_source) = $mentions_type
                    MATCH (d)-[mention_to_target]->(target)
                    WHERE type(mention_to_target) = $mentions_type
                }
                DELETE r
                """,
                session_id=session_id,
                mentions_type="MENTIONS",
            ).consume()

            orphan_result = tx.run(
                """
                MATCH (e:Entity {session_id: $session_id})
                WHERE NOT EXISTS {
                    MATCH (:Document {session_id: $session_id})-[mention]->(e)
                    WHERE type(mention) = $mentions_type
                }
                RETURN count(e) AS orphan_count
                """,
                session_id=session_id,
                mentions_type="MENTIONS",
            ).single()

            tx.run(
                """
                MATCH (e:Entity {session_id: $session_id})
                WHERE NOT EXISTS {
                    MATCH (:Document {session_id: $session_id})-[mention]->(e)
                    WHERE type(mention) = $mentions_type
                }
                DETACH DELETE e
                """,
                session_id=session_id,
                mentions_type="MENTIONS",
            ).consume()

            return {
                "deleted_documents": (
                    document_result["document_count"] if document_result else 0
                ),
                "deleted_orphan_entities": (
                    orphan_result["orphan_count"] if orphan_result else 0
                ),
            }

        with self.driver.session(database=self.database) as session:
            result = session.execute_write(delete_document_transaction)

        logger.info(
            "Deleted document %s from session %s: %s",
            file_document_id,
            session_id,
            result,
        )
        return result

    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    def retrieve_subgraph(
        self,
        session_id: str,
        entity_ids: list[str] | None = None,
        limit: int = 50,
    ) -> dict:
        """Retrieve a session-scoped subgraph with document provenance."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 500
        ):
            raise ValueError("limit must be between 1 and 500")

        query = """
        MATCH (source:Entity {session_id: $session_id})
        WHERE $entity_ids IS NULL
           OR source.entity_id IN $entity_ids
        OPTIONAL MATCH (source)-[r]-(target:Entity {
            session_id: $session_id
        })
        WHERE r IS NULL OR r.session_id = $session_id
        RETURN source, r, target
        LIMIT $limit
        """

        with self.driver.session(database=self.database) as session:
            records = list(
                session.run(
                    query,
                    session_id=session_id,
                    entity_ids=entity_ids,
                    limit=limit,
                )
            )

            nodes = {}
            relationships = []
            seen_relationships = set()
            document_ids = set()
            file_document_ids = set()

            for record in records:
                source = record["source"]
                target = record["target"]
                relationship = record["r"]

                if source:
                    source_id = source["entity_id"]
                    nodes[source_id] = {
                        "id": source_id,
                        "name": source.get("name", ""),
                        "type": source.get("entity_type", "UNKNOWN"),
                        "properties": self._clean_entity_properties(
                            dict(source)
                        ),
                        "documents": [],
                    }

                if target:
                    target_id = target["entity_id"]
                    nodes[target_id] = {
                        "id": target_id,
                        "name": target.get("name", ""),
                        "type": target.get("entity_type", "UNKNOWN"),
                        "properties": self._clean_entity_properties(
                            dict(target)
                        ),
                        "documents": [],
                    }

                if not relationship or not source or not target:
                    continue

                relationship_mapping = (
                    self._relationship_property_mapping(relationship)
                )

                relationship_document_id = relationship.get(
                    "document_id"
                )
                relationship_file_id = relationship.get(
                    "file_document_id"
                )
                relation_id = relationship.get("relation_id")

                if relationship_document_id:
                    document_ids.add(relationship_document_id)

                if relationship_file_id:
                    file_document_ids.add(relationship_file_id)

                relationship_properties = (
                    self._clean_relationship_properties(
                        relationship_mapping
                    )
                )

                # Neo4j returns an undirected traversal from both endpoints.
                # Deduplicate that repeated result without collapsing distinct
                # facts between the same source and target.
                if relation_id:
                    deduplication_key = ("relation_id", relation_id)
                else:
                    deduplication_key = (
                        "legacy",
                        source["entity_id"],
                        target["entity_id"],
                        relationship.type,
                        relationship.get("description", ""),
                        relationship.get("evidence", ""),
                        json.dumps(
                            relationship_properties,
                            sort_keys=True,
                            ensure_ascii=False,
                            default=str,
                        ),
                    )

                if deduplication_key in seen_relationships:
                    continue

                seen_relationships.add(deduplication_key)

                relationships.append({
                    "id": relation_id,
                    "source": source["entity_id"],
                    "target": target["entity_id"],
                    "type": relationship.type,
                    "description": relationship.get("description", ""),
                    "evidence": relationship.get("evidence", ""),
                    "properties": relationship_properties,
                    "documents": [],
                    "document_id": relationship_document_id,
                    "file_document_id": relationship_file_id,
                })

            if nodes:
                entity_provenance_query = """
                MATCH (d:Document {session_id: $session_id})
                      -[mention]->(e:Entity {session_id: $session_id})
                WHERE type(mention) = $mentions_type
                  AND e.entity_id IN $entity_ids
                RETURN e.entity_id AS entity_id,
                       collect(DISTINCT {
                           document_id: d.document_id,
                           filename: d.filename,
                           page_number: d.page_number
                       }) AS documents
                """

                provenance_records = session.run(
                    entity_provenance_query,
                    session_id=session_id,
                    mentions_type="MENTIONS",
                    entity_ids=list(nodes),
                )

                for provenance in provenance_records:
                    entity_id = provenance.get("entity_id")
                    if entity_id in nodes:
                        nodes[entity_id]["documents"] = [
                            self._document_metadata(document)
                            for document in provenance.get("documents", [])
                        ]

            if document_ids or file_document_ids:
                relationship_provenance_query = """
                MATCH (d:Document {session_id: $session_id})
                WHERE d.document_id IN $document_ids
                   OR properties(d)['file_document_id'] IN $file_document_ids
                WITH d,
                     CASE
                         WHEN d.document_id IN $document_ids
                         THEN d.document_id
                         ELSE properties(d)['file_document_id']
                     END AS provenance_id
                RETURN provenance_id,
                       collect(DISTINCT {
                           document_id: d.document_id,
                           filename: d.filename,
                           page_number: d.page_number
                       }) AS documents
                """

                provenance_records = session.run(
                    relationship_provenance_query,
                    session_id=session_id,
                    document_ids=list(document_ids),
                    file_document_ids=list(file_document_ids),
                )

                relationship_documents = {
                    provenance.get("provenance_id"): [
                        self._document_metadata(document)
                        for document in provenance.get("documents", [])
                    ]
                    for provenance in provenance_records
                }

                for relationship in relationships:
                    provenance_id = (
                        relationship["document_id"]
                        or relationship["file_document_id"]
                    )
                    relationship["documents"] = relationship_documents.get(
                        provenance_id,
                        [],
                    )

        return {
            "nodes": list(nodes.values()),
            "relationships": relationships,
        }

    def find_entities(
        self,
        session_id: str,
        query_text: str,
        limit: int = 20,
    ) -> list[str]:
        """Find session-owned entities whose names occur in a question."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        if not isinstance(query_text, str):
            raise TypeError("query_text must be a string.")

        terms = [
            term.casefold()
            for term in re.findall(r"[A-Za-z0-9_'-]{3,}", query_text)
        ]

        if not terms:
            return []

        query = """
        MATCH (e:Entity {session_id: $session_id})
        WHERE any(term IN $terms WHERE
            toLower(coalesce(e.name, '')) CONTAINS term)
        RETURN e.entity_id AS entity_id
        ORDER BY e.name
        LIMIT $limit
        """

        with self.driver.session(database=self.database) as session:
            records = session.run(
                query,
                session_id=session_id,
                terms=terms,
                limit=limit,
            )

            return [
                record["entity_id"]
                for record in records
                if record.get("entity_id")
            ]

    def delete_session(self, session_id: str) -> dict:
        """Delete all graph nodes and relationships owned by a session."""
        self._ensure_open()
        session_id = self._validate_session_id(session_id)

        def delete_session_transaction(tx):
            count_result = tx.run(
                """
                MATCH (n {session_id: $session_id})
                RETURN count(n) AS node_count
                """,
                session_id=session_id,
            ).single()

            node_count = (
                count_result["node_count"] if count_result else 0
            )

            tx.run(
                """
                MATCH (n {session_id: $session_id})
                DETACH DELETE n
                """,
                session_id=session_id,
            ).consume()

            return node_count

        with self.driver.session(database=self.database) as session:
            deleted_nodes = session.execute_write(
                delete_session_transaction
            )

        logger.info(
            "Deleted %s graph nodes for session %s",
            deleted_nodes,
            session_id,
        )

        return {
            "deleted_nodes": deleted_nodes,
            "session_id": session_id,
        }

    def close(self) -> None:
        """Close the Neo4j driver only when this instance owns it."""
        if getattr(self, "_closed", False):
            return

        if getattr(self, "_owns_driver", True):
            self.driver.close()

        self._closed = True
        logger.info("Neo4j connection closed.")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
