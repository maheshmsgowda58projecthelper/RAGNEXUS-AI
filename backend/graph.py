
"""LangGraph workflow construction for the Self-RAG application."""

import logging
import time

from langgraph.graph import END, START, StateGraph

from backend.nodes import RAGNodes, RAGState

logger = logging.getLogger(__name__)

EMPTY_GRAPH = {
    "nodes": [],
    "relationships": [],
}

NO_EVIDENCE_ANSWER = (
    "I couldn't find sufficiently relevant information in the uploaded "
    "documents to answer this question. Please try rephrasing your "
    "question or check whether the relevant information is present "
    "in the uploaded documents."
)

GRADING_ERROR_ANSWER = (
    "I couldn't reliably evaluate the retrieved document evidence because "
    "the relevance-checking service encountered an error. Please try "
    "again shortly."
)

UNGROUNDED_ANSWER = (
    "I couldn't verify that the generated answer is sufficiently supported "
    "by the uploaded documents. Please try rephrasing your question or "
    "check the relevant source material."
)


def _timed_node(node, timing_key: str):
    """Measure a node and accumulate its execution time across retries."""

    def timed(state: RAGState) -> dict:
        started = time.perf_counter()
        updates = node(state)
        elapsed = time.perf_counter() - started

        return {
            **updates,
            timing_key: state.get(timing_key, 0.0) + elapsed,
        }

    return timed


def _add_processing_nodes(workflow, nodes):
    """Register the timed RAG processing nodes."""
    workflow.add_node("cache_lookup", nodes.cache_lookup)

    workflow.add_node(
        "retrieve",
        _timed_node(nodes.retrieve, "retrieval_seconds"),
    )

    workflow.add_node(
        "grade_documents",
        _timed_node(nodes.grade_documents, "retrieval_seconds"),
    )

    workflow.add_node(
        "generate",
        _timed_node(nodes.generate, "generation_seconds"),
    )

    workflow.add_node(
        "grade_hallucination",
        _timed_node(
            nodes.grade_hallucination,
            "generation_seconds",
        ),
    )

    workflow.add_node(
        "grade_answer",
        _timed_node(nodes.grade_answer, "generation_seconds"),
    )

    workflow.add_node("extract_graph", nodes.extract_graph)
    workflow.add_node("store_cache", nodes.store_cache)


def _add_rejection_nodes(workflow):
    """Register safe terminal responses for failed validation."""

    def reject_no_evidence(state: RAGState) -> dict:
        """Return a safe response when relevant evidence is unavailable."""
        logger.warning(
            "No relevant evidence found after retrieval retries. "
            "session_id=%s",
            state.get("session_id"),
        )

        return {
            "answer": NO_EVIDENCE_ANSWER,
            "grounded": False,
            "answer_relevant": False,
            "graph_data": EMPTY_GRAPH,
            "graph_context": "",
        }

    def reject_grading_failure(state: RAGState) -> dict:
        """Stop processing when document relevance grading fails."""
        logger.error(
            "Document relevance grading failed. session_id=%s",
            state.get("session_id"),
        )

        errors = list(state.get("errors", []))

        if not errors:
            errors.append("Document relevance grading failed.")

        return {
            "answer": GRADING_ERROR_ANSWER,
            "grounded": False,
            "answer_relevant": False,
            "graph_data": EMPTY_GRAPH,
            "graph_context": "",
            "errors": errors,
        }

    def reject_ungrounded_answer(state: RAGState) -> dict:
        """Discard an answer that remains unsupported after retry."""
        logger.warning(
            "Answer remained ungrounded after retry. "
            "session_id=%s",
            state.get("session_id"),
        )

        return {
            "answer": UNGROUNDED_ANSWER,
            "grounded": False,
            "answer_relevant": False,
            "graph_data": EMPTY_GRAPH,
            "graph_context": "",
        }

    workflow.add_node("reject_no_evidence", reject_no_evidence)
    workflow.add_node("reject_grading_failure", reject_grading_failure)
    workflow.add_node("reject_ungrounded", reject_ungrounded_answer)


def _add_rewrite_nodes(workflow, nodes):
    """Register independent retrieval and grounding rewrite nodes."""

    def rewrite_for_retrieval(state: RAGState) -> dict:
        """Prepare a retrieval-specific query rewrite."""
        return nodes.rewrite_question({
            **state,
            "rewrite_reason": "retrieval",
        })

    def rewrite_for_grounding(state: RAGState) -> dict:
        """Prepare a grounding-specific query rewrite."""
        return nodes.rewrite_question({
            **state,
            "rewrite_reason": "grounding",
        })

    workflow.add_node("rewrite_retrieval", rewrite_for_retrieval)
    workflow.add_node("rewrite_grounding", rewrite_for_grounding)


def _add_workflow_edges(workflow):
    """Connect RAG nodes using validation and retry conditions."""

    workflow.add_edge(START, "cache_lookup")

    def route_cache(state: RAGState) -> str:
        """Skip processing when a valid cached answer is available."""
        return "cached" if state.get("cache_hit") else "retrieve"

    workflow.add_conditional_edges(
        "cache_lookup",
        route_cache,
        {
            "cached": END,
            "retrieve": "retrieve",
        },
    )

    workflow.add_edge("retrieve", "grade_documents")

    def route_documents(state: RAGState) -> str:
        """Route according to document relevance and retry status."""
        if state.get("grading_failed", False):
            return "grading_failure"

        if state.get("relevant", False):
            return "generate"

        if state.get("retrieval_retry_count", 0) < 1:
            return "rewrite"

        return "no_evidence"

    workflow.add_conditional_edges(
        "grade_documents",
        route_documents,
        {
            "grading_failure": "reject_grading_failure",
            "generate": "generate",
            "rewrite": "rewrite_retrieval",
            "no_evidence": "reject_no_evidence",
        },
    )

    workflow.add_edge("rewrite_retrieval", "retrieve")

    def route_generated_answer(state: RAGState) -> str:
        """Prevent grounding checks when evidence is unavailable."""
        if (
            state.get("relevant", False)
            and state.get("context", "").strip()
            and not state.get("grading_failed", False)
        ):
            return "grade"

        return "stop"

    workflow.add_conditional_edges(
        "generate",
        route_generated_answer,
        {
            "grade": "grade_hallucination",
            "stop": END,
        },
    )

    def route_grounding(state: RAGState) -> str:
        """Retry an ungrounded answer independently of retrieval."""
        if state.get("grounded", False):
            return "grade_answer"

        if state.get("grounding_retry_count", 0) < 1:
            return "rewrite"

        return "reject"

    workflow.add_conditional_edges(
        "grade_hallucination",
        route_grounding,
        {
            "grade_answer": "grade_answer",
            "rewrite": "rewrite_grounding",
            "reject": "reject_ungrounded",
        },
    )

    workflow.add_edge("rewrite_grounding", "retrieve")

    def route_answer_validation(state: RAGState) -> str:
        """Extract a graph only from grounded, relevant answers."""
        if (
            state.get("relevant", False)
            and state.get("grounded", False)
            and state.get("answer_relevant", False)
            and not state.get("grading_failed", False)
        ):
            return "extract_graph"

        return "skip_graph"

    workflow.add_conditional_edges(
        "grade_answer",
        route_answer_validation,
        {
            "extract_graph": "extract_graph",
            "skip_graph": END,
        },
    )

    workflow.add_edge("extract_graph", "store_cache")
    workflow.add_edge("store_cache", END)


# pylint: disable=too-many-arguments,too-many-positional-arguments
def build_rag_graph(
    vector_store,
    graph_store,
    semantic_cache=None,
    llm=None,
    keyword_store=None,
    corpus_coordinator=None,
):
    """Build a compiled, dependency-injected Self-RAG workflow."""

    nodes = RAGNodes(
        vector_store=vector_store,
        graph_store=graph_store,
        semantic_cache=semantic_cache,
        llm=llm,
        keyword_store=keyword_store,
    )

    workflow = StateGraph(RAGState)

    _add_processing_nodes(workflow, nodes)
    _add_rejection_nodes(workflow)
    _add_rewrite_nodes(workflow, nodes)
    _add_workflow_edges(workflow)

    compiled_graph = workflow.compile()

    # Share the same coordinator used by document ingestion.
    compiled_graph.corpus_coordinator = corpus_coordinator

    logger.info("Self-RAG LangGraph workflow compiled.")

    return compiled_graph


def _capture_corpus_snapshot(
    graph,
    session_id: str,
    fallback_version: str,
    corpus_coordinator=None,
):
    """Capture one immutable corpus generation/version for this request."""

    coordinator = (
        corpus_coordinator
        if corpus_coordinator is not None
        else getattr(graph, "corpus_coordinator", None)
    )

    if coordinator is None:
        return "legacy", fallback_version

    snapshot = coordinator.snapshot(session_id)

    generation_id = getattr(snapshot, "generation_id", None)
    corpus_version = getattr(snapshot, "corpus_version", None)

    if not isinstance(generation_id, str) or not generation_id.strip():
        raise ValueError(
            "Corpus coordinator returned an invalid generation_id."
        )

    if not isinstance(corpus_version, str) or not corpus_version.strip():
        raise ValueError(
            "Corpus coordinator returned an invalid corpus_version."
        )

    return generation_id, corpus_version


# pylint: disable=too-many-arguments,too-many-positional-arguments
def run_rag(
    graph,
    session_id: str,
    question: str,
    chat_history: str = "",
    corpus_version: str = "default",
    corpus_coordinator=None,
) -> dict:
    """Execute the RAG graph against one pinned corpus generation."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if not isinstance(corpus_version, str) or not corpus_version.strip():
        raise ValueError("corpus_version must be a non-empty string.")

    if not isinstance(chat_history, str):
        raise TypeError("chat_history must be a string.")

    original_question = question.strip()

    # Capture exactly once. Every node and retry in this invocation must
    # use this generation and version, even if ingestion activates another.
    corpus_generation, request_corpus_version = _capture_corpus_snapshot(
        graph=graph,
        session_id=session_id,
        fallback_version=corpus_version,
        corpus_coordinator=corpus_coordinator,
    )

    initial_state: RAGState = {
        "session_id": session_id,
        "corpus_generation": corpus_generation,
        "corpus_version": request_corpus_version,
        "question": original_question,
        "original_question": original_question,
        "retrieval_query": original_question,
        "chat_history": chat_history,
        "retry_count": 0,
        "retrieval_retry_count": 0,
        "grounding_retry_count": 0,
        "cache_hit": False,
        "cache_stored": False,
        "cache_status": "DISABLED",
        "documents": [],
        "retrieved_documents": [],
        "retrieved_count": 0,
        "context": "",
        "retrieved_context": "",
        "sources": [],
        "citations": [],
        "retrieval_seconds": 0.0,
        "generation_seconds": 0.0,
        "graph_data": EMPTY_GRAPH,
        "graph_context": "",
        "graph_extraction_error": False,
        "relevant": False,
        "grounded": False,
        "answer_relevant": False,
        "grading_failed": False,
        "answer_quality_evaluation": None,
        "retrieval_evaluation": None,
        "errors": [],
    }

    total_started = time.perf_counter()

    result = graph.invoke(initial_state)

    total_seconds = time.perf_counter() - total_started

    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "citations": result.get("citations", []),
        "retrieved_count": result.get("retrieved_count", 0),

        # Evidence and context.
        "context": result.get("context", ""),
        "retrieved_context": result.get("retrieved_context", ""),
        "retrieved_documents": result.get("retrieved_documents", []),

        # Timing.
        "retrieval_seconds": result.get("retrieval_seconds", 0.0),
        "generation_seconds": result.get("generation_seconds", 0.0),
        "total_seconds": total_seconds,

        # Knowledge graph.
        "graph_data": result.get("graph_data", EMPTY_GRAPH),
        "graph_context": result.get("graph_context", ""),
        "graph_extraction_error": result.get(
            "graph_extraction_error",
            False,
        ),

        # Cache information.
        "cache_hit": result.get("cache_hit", False),
        "cache_status": result.get("cache_status", "DISABLED"),
        "cache_stored": result.get("cache_stored", False),

        # Always return the snapshot captured before graph execution.
        "corpus_version": request_corpus_version,
        "corpus_generation": corpus_generation,

        # Restored or previously calculated evaluation results.
        "answer_quality_evaluation": result.get(
            "answer_quality_evaluation",
        ),
        "retrieval_evaluation": result.get(
            "retrieval_evaluation",
        ),

        # Validation status.
        "relevant": result.get("relevant", False),
        "grounded": result.get("grounded", False),
        "answer_relevant": result.get("answer_relevant", False),
        "grading_failed": result.get("grading_failed", False),

        # Retry information.
        "retrieval_retry_count": result.get(
            "retrieval_retry_count",
            0,
        ),
        "grounding_retry_count": result.get(
            "grounding_retry_count",
            0,
        ),

        "errors": result.get("errors", []),
        "question": original_question,
    }
