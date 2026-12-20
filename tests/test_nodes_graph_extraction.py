
"""Tests for knowledge-graph extraction in Self-RAG nodes."""

import json
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.nodes import RAGNodes
from tests.fakes import (
    EMPTY_GRAPH,
    GRAPH_RESPONSE,
    FakeGraphStore,
    FakeVectorStore,
)


SESSION_ID = str(uuid4())


def make_llm(response):
    """Create a fake language model returning a fixed response."""
    return RunnableLambda(lambda _prompt: AIMessage(content=response))


def test_extract_graph_writes_question_relevant_entities():
    """Verify graph extraction writes entities and relationships per session."""
    document = Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={
            "filename": "python.txt",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
            "page": 1,
        },
    )
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(GRAPH_RESPONSE),
    )

    state = {
        "session_id": SESSION_ID,
        "question": "Who created Python?",
        "original_question": "Who created Python?",
        "answer": "Guido van Rossum created Python.",
        "context": "Guido van Rossum created Python.",
        "documents": [document],
    }

    result = nodes.extract_graph(state)

    assert result["graph_extraction_error"] is False
    assert len(graph.entities) == 2
    assert len(graph.relationships) == 1
    assert len(graph.documents) == 1
    assert len(graph.links) == 2
    assert graph.requested_session == SESSION_ID
    assert graph.entities[0]["session_id"] == SESSION_ID
    assert graph.relationships[0]["session_id"] == SESSION_ID

def test_extract_graph_falls_back_when_neo4j_returns_empty_graph():
    """Verify empty Neo4j retrieval uses the validated local graph."""
    graph = FakeGraphStore(data=EMPTY_GRAPH)
    document = Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={
            "filename": "python.txt",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
            "page": 1,
        },
    )
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(GRAPH_RESPONSE),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "Who created Python?",
        "original_question": "Who created Python?",
        "answer": "Guido van Rossum created Python.",
        "context": document.page_content,
        "documents": [document],
    })

    assert result["graph_extraction_error"] is False
    assert len(result["graph_data"]["nodes"]) == 2
    assert len(result["graph_data"]["relationships"]) == 1
    assert {
        node["name"] for node in result["graph_data"]["nodes"]
    } == {"Python", "Guido van Rossum"}

def test_extract_graph_falls_back_when_neo4j_returns_incomplete_graph():
    """Verify incomplete Neo4j retrieval uses the validated local graph."""
    incomplete_graph = {
        "nodes": [
            {
                "id": "unknown-entity",
                "name": "Unknown",
                "type": "UNKNOWN",
                "documents": [],
            }
        ],
        "relationships": [],
    }
    graph = FakeGraphStore(data=incomplete_graph)
    document = Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={
            "filename": "python.txt",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
            "page": 1,
        },
    )
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(GRAPH_RESPONSE),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "Who created Python?",
        "original_question": "Who created Python?",
        "answer": "Guido van Rossum created Python.",
        "context": document.page_content,
        "documents": [document],
    })

    assert result["graph_extraction_error"] is False
    assert len(result["graph_data"]["nodes"]) == 2
    assert len(result["graph_data"]["relationships"]) == 1
    assert {
        node["name"] for node in result["graph_data"]["nodes"]
    } == {"Python", "Guido van Rossum"}

def test_extract_graph_accepts_certificate_names_with_colons():
    """Verify certificate titles containing colons pass entity validation."""
    evidence = "Anthropic: Model Context Protocol: Advanced Topics [Credential]"
    response = {
        "entities": [
            {
                "name": "Model Context Protocol: Advanced Topics",
                "type": "Credential",
                "description": "Anthropic certificate",
                "evidence": evidence,
            }
        ],
        "relationships": [],
    }
    document = Document(
        page_content=evidence,
        metadata={
            "filename": "certificates.pdf",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
            "page": 1,
        },
    )
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(json.dumps(response)),
    )
    state = {
        "session_id": SESSION_ID,
        "question": "What certificates are listed?",
        "original_question": "What certificates are listed?",
        "answer": "Model Context Protocol: Advanced Topics.",
        "context": evidence,
        "documents": [document],
    }

    result = nodes.extract_graph(state)

    assert result["graph_extraction_error"] is False
    assert len(graph.entities) == 1
    assert graph.entities[0]["name"] == (
        "Model Context Protocol: Advanced Topics"
    )


def test_extract_graph_uses_evidence_specific_document_provenance():
    """Link graph facts only to the documents supporting their evidence."""
    response = GRAPH_RESPONSE
    documents = [
        Document(
            page_content="Python is a programming language.",
            metadata={
                "filename": "python.txt",
                "document_id": "doc-1",
                "file_document_id": "file-1",
            },
        ),
        Document(
            page_content="Guido van Rossum created Python.",
            metadata={
                "filename": "guido.txt",
                "document_id": "doc-2",
                "file_document_id": "file-2",
            },
        ),
    ]
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(response),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "Who created Python?",
        "answer": (
            "Guido van Rossum created Python, "
            "which is a programming language."
        ),
        "context": "\n".join(
            document.page_content for document in documents
        ),
        "documents": documents,
    })

    assert result["graph_extraction_error"] is False
    entity_ids = {
        entity["name"]: entity["entity_id"]
        for entity in graph.entities
    }
    assert {
        (link["document_id"], link["entity_id"])
        for link in graph.links
    } == {
        ("doc-1", entity_ids["Python"]),
        ("doc-2", entity_ids["Guido van Rossum"]),
    }
    assert len(graph.relationships) == 1
    assert graph.relationships[0]["document_id"] == "doc-2"
    assert graph.relationships[0]["file_document_id"] == "file-2"


def test_extract_graph_uses_original_retrieved_documents():
    """Verify graph extraction uses original retrieval for context and evidence."""
    response = GRAPH_RESPONSE
    captured_inputs = {}

    filtered_document = Document(
        page_content="Python is a programming language.",
        metadata={
            "filename": "python.txt",
            "document_id": "doc-1",
            "file_document_id": "file-1",
        },
    )
    original_document = Document(
        page_content="Guido van Rossum created Python.",
        metadata={
            "filename": "guido.txt",
            "document_id": "doc-2",
            "file_document_id": "file-2",
        },
    )

    def capture_prompt(prompt):
        """Capture graph extraction inputs and return a valid response."""
        captured_inputs["prompt"] = prompt.to_string()
        return AIMessage(content=response)

    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=RunnableLambda(capture_prompt),
    )

    filtered_context = "Python is a programming language."
    original_context = (
        "Python is a programming language. "
        "Guido van Rossum created Python."
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "Who created Python?",
        "answer": "Guido van Rossum created Python.",
        "context": filtered_context,
        "retrieved_context": original_context,
        "documents": [filtered_document],
        "retrieved_documents": [
            filtered_document,
            original_document,
        ],
    })

    assert "Python is a programming language." in captured_inputs["prompt"]
    assert "Guido van Rossum created Python." in captured_inputs["prompt"]
    assert "[Source: doc-1]" in captured_inputs["prompt"]
    assert "[Source: doc-2]" in captured_inputs["prompt"]
    assert result["graph_extraction_error"] is False
    assert len(graph.entities) == 2
    assert len(graph.relationships) == 1
    assert {
        link["document_id"] for link in graph.links
    } == {"doc-1", "doc-2"}



def test_extract_graph_uses_only_originally_retrieved_chunks():
    """Verify graph extraction excludes chunks outside original retrieval."""
    retrieved_document = Document(
        page_content="Python is a programming language.",
        metadata={
            "filename": "cv.pdf",
            "page": 1,
            "document_id": "doc-1",
            "file_document_id": "cv-hash",
        },
    )
    additional_document = Document(
        page_content="Guido van Rossum created Python.",
        metadata={
            "filename": "cv.pdf",
            "page": 2,
            "document_id": "doc-2",
            "file_document_id": "cv-hash",
        },
    )
    unrelated_document = Document(
        page_content="Java is used in enterprise applications.",
        metadata={
            "filename": "other.pdf",
            "page": 1,
            "document_id": "doc-3",
            "file_document_id": "other-hash",
        },
    )

    response = {
        "entities": [
            {
                "name": "Python",
                "type": "Programming Language",
                "description": "A programming language.",
                "evidence": "Python is a programming language.",
            }
        ],
        "relationships": [],
    }

    captured_inputs = {}

    def capture_prompt(prompt):
        """Capture graph extraction context and return valid evidence."""
        captured_inputs["prompt"] = prompt.to_string()
        return AIMessage(content=json.dumps(response))

    vector = FakeVectorStore([
        retrieved_document,
        additional_document,
        unrelated_document,
    ])
    graph = FakeGraphStore()
    nodes = RAGNodes(
        vector,
        graph,
        llm=RunnableLambda(capture_prompt),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "What is Python?",
        "answer": "Python is a programming language.",
        "documents": [retrieved_document],
        "retrieved_documents": [retrieved_document],
    })

    prompt = captured_inputs["prompt"]

    assert "Python is a programming language." in prompt
    assert "Guido van Rossum created Python." not in prompt
    assert "Java is used in enterprise applications." not in prompt

    assert result["graph_extraction_error"] is False
    assert len(graph.entities) == 1
    assert graph.entities[0]["name"] == "Python"

    assert {
        document["document_id"]
        for document in graph.documents
    } == {"doc-1"}

    # Graph extraction must not perform another vector-store retrieval.
    assert vector.requested_session is None


def test_extract_graph_accepts_pdf_hyphenated_evidence():
    """Verify PDF line-break hyphenation does not break evidence matching."""
    response = """
    {
        "entities": [
            {
                "name": "NLP",
                "type": "Technology",
                "description": "Natural Language Processing",
                "evidence": "Natural Language Pro-cessing (NLP)"
            }
        ],
        "relationships": []
    }
    """
    document = Document(
        page_content="Natural Language Pro-\ncessing (NLP) is a field of AI.",
        metadata={
            "filename": "resume.txt",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
        },
    )
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(response),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "What is NLP?",
        "answer": "NLP means Natural Language Processing.",
        "context": document.page_content,
        "documents": [document],
    })

    assert result["graph_extraction_error"] is False
    assert len(graph.entities) == 1
    assert graph.entities[0]["name"] == "NLP"


def test_extract_graph_rejects_unsupported_evidence():
    """Verify unsupported graph evidence prevents all graph writes."""
    response = """
    {
        "entities": [
            {
                "name": "Python",
                "type": "Programming Language",
                "description": "A programming language",
                "evidence": "Python was invented on Mars."
            }
        ],
        "relationships": []
    }
    """
    document = Document(
        page_content="Python is a programming language.",
        metadata={
            "filename": "python.txt",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
        },
    )
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(response),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "What is Python?",
        "answer": "Python is a programming language.",
        "context": document.page_content,
        "documents": [document],
    })

    assert result["graph_extraction_error"] is True
    assert not graph.documents
    assert not graph.entities
    assert not graph.relationships
    assert not graph.links


def test_extract_graph_does_not_write_when_no_entities():
    """Verify an empty graph extraction does not write to Neo4j."""
    graph = FakeGraphStore()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm('{"entities": [], "relationships": []}'),
    )

    result = nodes.extract_graph({
        "session_id": SESSION_ID,
        "question": "What is Python?",
        "answer": "Python is a programming language.",
        "context": "Python is a programming language.",
        "documents": [],
    })

    assert result["graph_extraction_error"] is False
    assert result["graph_data"] == EMPTY_GRAPH
    assert not graph.entities
    assert not graph.relationships


def test_extract_graph_rejects_truncated_response():
    """Verify truncated LLM responses never reach the graph store."""
    graph = FakeGraphStore()
    truncated_llm = RunnableLambda(
        lambda _prompt: AIMessage(
            content='{"entities":',
            response_metadata={"finish_reason": "length"},
        )
    )
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=truncated_llm,
    )
    answer = "Python is a programming language."
    state = {
        "session_id": SESSION_ID,
        "question": "What is Python?",
        "answer": answer,
        "context": answer,
        "documents": [],
    }

    result = nodes.extract_graph(state)

    assert result["graph_extraction_error"] is True
    assert result["graph_data"] == EMPTY_GRAPH
    assert state["answer"] == answer
    assert not graph.entities
    assert not graph.relationships
    assert not graph.documents


def test_extract_graph_failure_preserves_answer():
    """Verify graph failures do not discard the generated answer."""

    class BrokenGraph(FakeGraphStore):
        """Graph store that simulates a Neo4j write failure."""

        def write_graph(self, session_id, documents, entities, relationships):
            """Simulate an atomic database transaction failure."""
            del session_id, documents, entities, relationships
            raise RuntimeError("Neo4j unavailable")

    graph = BrokenGraph()
    nodes = RAGNodes(
        FakeVectorStore(),
        graph,
        llm=make_llm(GRAPH_RESPONSE),
    )
    answer = "Guido van Rossum created Python."
    document = Document(
        page_content=(
            "Python is a programming language. "
            "Guido van Rossum created Python."
        ),
        metadata={
            "filename": "python.txt",
            "document_id": "chunk-1",
            "file_document_id": "file-1",
        },
    )
    state = {
        "session_id": SESSION_ID,
        "question": "Who created Python?",
        "answer": answer,
        "context": document.page_content,
        "documents": [document],
    }

    result = nodes.extract_graph(state)

    assert result["graph_extraction_error"] is True
    assert state["answer"] == answer
