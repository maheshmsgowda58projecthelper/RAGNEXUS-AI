"""Shared fake dependencies and fixtures for backend tests."""

EMPTY_GRAPH = {"nodes": [], "relationships": []}

GRAPH_RESPONSE = """
{
    "entities": [
        {
            "name": "Python",
            "type": "Programming Language",
            "description": "A programming language",
            "evidence": "Python is a programming language."
        },
        {
            "name": "Guido van Rossum",
            "type": "Person",
            "description": "Creator of Python",
            "evidence": "Guido van Rossum created Python."
        }
    ],
    "relationships": [
        {
            "source": "Guido van Rossum",
            "target": "Python",
            "type": "CREATED",
            "description": "Guido created Python",
            "evidence": "Guido van Rossum created Python."
        }
    ]
}
"""



class FakeVectorStore:
    """Provide predictable session-aware vector retrieval."""

    def __init__(self, documents=None):
        """Initialize retrieval tracking."""
        self.documents = documents or []
        self.retrieve_calls = 0
        self.requested_sessions = []
        self.search_queries = []
        self.requested_k = []

    @property
    def requested_session(self):
        """Return the most recently requested session."""
        return (
            self.requested_sessions[-1]
            if self.requested_sessions
            else None
        )

    def similarity_search(self, session_id, question, k=None):
        """Return documents and record the retrieval parameters."""
        self.retrieve_calls += 1
        self.requested_sessions.append(session_id)
        self.search_queries.append(question)
        self.requested_k.append(k)

        if k is None:
            return self.documents

        return self.documents[:k]

    def get_all_documents(self, session_id):
        """Return all stored documents for the requested session."""
        self.requested_sessions.append(session_id)
        return self.documents

    def delete_session(self, session_id):
        """Record a session-specific vector deletion."""
        self.requested_sessions.append(session_id)


class FakeGraphStore:
    """Provide predictable question-time graph operations."""

    def __init__(self, data=None):
        """Initialize graph operation tracking."""
        self.data = data
        self.documents = []
        self.entities = []
        self.relationships = []
        self.links = []
        self.retrieve_calls = 0
        self.requested_sessions = []

    @property
    def requested_session(self):
        """Return the most recently requested session."""
        return (
            self.requested_sessions[-1]
            if self.requested_sessions
            else None
        )

    def _record_session(self, session_id):
        """Record the session used by a graph operation."""
        self.requested_sessions.append(session_id)

    def add_document(self, session_id, document_id, filename, **metadata):
        """Record a supporting document."""
        self._record_session(session_id)
        self.documents.append({
            "session_id": session_id,
            "document_id": document_id,
            "filename": filename,
            "page_number": metadata.get("page_number"),
            "content": metadata.get("content", ""),
            "file_document_id": metadata.get("file_document_id"),
        })

    def add_entity(
        self,
        session_id,
        entity_id,
        name,
        entity_type="UNKNOWN",
        description="",
    ):
        """Record an extracted entity."""
        self._record_session(session_id)
        self.entities.append({
            "session_id": session_id,
            "entity_id": entity_id,
            "name": name,
            "entity_type": entity_type,
            "description": description,
        })

    def add_relationship(
        self,
        session_id,
        source_entity_id,
        target_entity_id,
        relationship_type,
        description="",
        **provenance,
    ):
        """Record an extracted relationship."""
        self._record_session(session_id)
        self.relationships.append({
            "session_id": session_id,
            "source_entity_id": source_entity_id,
            "target_entity_id": target_entity_id,
            "relationship_type": relationship_type,
            "description": description,
            "file_document_id": provenance.get("file_document_id"),
            "document_id": provenance.get("document_id"),
        })
        return True

    def link_document_to_entity(self, session_id, document_id, entity_id):
        """Record document-to-entity provenance."""
        self._record_session(session_id)
        self.links.append({
            "session_id": session_id,
            "document_id": document_id,
            "entity_id": entity_id,
        })
        return True


    def write_graph(self, session_id, documents, entities, relationships):
        """Record an atomic graph write for tests."""
        entity_ids = {
            entity["name"].casefold(): entity["id"]
            for entity in entities
        }

        new_documents = [
            {
                "session_id": session_id,
                "document_id": document["document_id"],
                "filename": document.get("filename", "Unknown source"),
                "page_number": document.get("page_number"),
                "content": document.get("content", ""),
                "file_document_id": document.get("file_document_id"),
            }
            for document in documents
        ]

        new_entities = [
            {
                "session_id": session_id,
                "entity_id": entity["id"],
                "name": entity["name"],
                "entity_type": entity.get("type", "UNKNOWN"),
                "description": entity.get("description", ""),
            }
            for entity in entities
        ]

        new_links = [
            {
                "session_id": session_id,
                "document_id": entity["provenance"]["document_id"],
                "entity_id": entity["id"],
            }
            for entity in entities
        ]

        new_relationships = [
            {
                "session_id": session_id,
                "source_entity_id": entity_ids[
                    relationship["source"].casefold()
                ],
                "target_entity_id": entity_ids[
                    relationship["target"].casefold()
                ],
                "relationship_type": relationship["type"],
                "description": relationship["description"],
                "document_id": relationship["provenance"].get(
                    "document_id"
                ),
                "file_document_id": relationship["provenance"].get(
                    "file_document_id"
                ),
            }
            for relationship in relationships
        ]

        # Publish the staged records only after all preparation succeeds.
        self._record_session(session_id)
        self.documents.extend(new_documents)
        self.entities.extend(new_entities)
        self.links.extend(new_links)
        self.relationships.extend(new_relationships)



    def retrieve_subgraph(self, session_id, entity_ids=None, limit=50):
        """Return graph data scoped to the requested session."""
        del entity_ids, limit
        self._record_session(session_id)
        self.retrieve_calls += 1

        if self.data is not None:
            return self.data

        return {
            "nodes": [
                {
                    "id": entity["entity_id"],
                    "name": entity["name"],
                    "type": entity["entity_type"],
                    "documents": [],
                }
                for entity in self.entities
                if entity["session_id"] == session_id
            ],
            "relationships": [
                {
                    "source": relationship["source_entity_id"],
                    "target": relationship["target_entity_id"],
                    "type": relationship["relationship_type"],
                    "description": relationship["description"],
                    "documents": [],
                }
                for relationship in self.relationships
                if relationship["session_id"] == session_id
            ],
        }


class FakeCache:
    """Provide configurable semantic-cache behavior."""

    def __init__(self, cached=None, store_result=True):
        """Initialize the fake cache."""
        self.cached = cached
        self.store_result = store_result
        self.stored = []

    def lookup(self, session_id, question):
        """Return the configured cached response."""
        del session_id, question
        return self.cached

    def store(self, session_id, question, response):
        """Record a cache entry and return its simulated cache ID."""
        self.stored.append((session_id, question, response))

        if not self.store_result:
            return None

        return f"fake-cache-{len(self.stored)}"

class FakeKeywordStore:
    """Provide predictable session-aware keyword retrieval."""

    def __init__(self, documents=None):
        """Initialize keyword search tracking."""
        self.documents = documents or []
        self.retrieve_calls = 0
        self.requested_sessions = []
        self.requested_k = []

    @property
    def requested_session(self):
        """Return the most recently requested session."""
        return (
            self.requested_sessions[-1]
            if self.requested_sessions
            else None
        )

    def keyword_search(self, session_id, question, k=None):
        """Return configured documents and record search arguments."""
        del question
        self.retrieve_calls += 1
        self.requested_sessions.append(session_id)
        self.requested_k.append(k)
        return self.documents

    def delete_session(self, session_id):
        """Record a session-specific keyword deletion."""
        self.requested_sessions.append(session_id)
