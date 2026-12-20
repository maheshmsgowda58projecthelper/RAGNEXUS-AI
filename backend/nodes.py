
"""LangGraph processing nodes for the session-isolated Self-RAG system."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from groq import APIError
from httpx import HTTPError
from langchain_core.documents import Document
from redis.exceptions import RedisError

from backend.config import get_settings
from backend.errors import (
    COMMON_LOOKUP_ERRORS,
    COMMON_OPERATION_ERRORS,
)
from backend.graph_extraction import GraphExtractor
from backend.llm_utils import (
    create_chat_groq,
    invoke_prompt,
    parse_json_object,
    response_text as _message_text,
    supports_keyword,
)
from backend.prompts import (
    ANSWER_GRADER_PROMPT,
    DOCUMENT_GRADER_PROMPT,
    HALLUCINATION_GRADER_PROMPT,
    QUESTION_REWRITE_PROMPT,
    RAG_PROMPT,
)
from backend.retriever import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

CACHE_ERRORS = (
    RedisError,
    *COMMON_OPERATION_ERRORS,
)

LLM_ERRORS = (
    APIError,
    HTTPError,
    *COMMON_OPERATION_ERRORS,
    *COMMON_LOOKUP_ERRORS,
)

EMPTY_GRAPH = {
    "nodes": [],
    "relationships": [],
}


def _get_corpus_version(cache, session_id: str):
    """Get the session corpus version when supported by the cache."""
    get_version = getattr(cache, "get_corpus_version", None)

    if callable(get_version):
        return get_version(session_id)  # pylint: disable=not-callable

    return None


def _parse_json(text: str) -> dict:
    """Parse a JSON object returned by an LLM."""
    return parse_json_object(
        text,
        invalid_json_message="LLM response did not contain valid JSON.",
        invalid_object_message="Expected a JSON object.",
        catch_fallback_error=False,
    )


class RAGState(TypedDict, total=False):
    """State shared by all nodes in the RAG workflow."""

    session_id: str
    question: str
    original_question: str
    retrieval_query: str
    chat_history: str

    documents: list[Document]
    retrieved_documents: list[Document]
    retrieved_count: int
    retrieved_context: str
    context: str

    graph_context: str
    graph_data: dict
    answer: str

    sources: list[dict]
    citations: list[str]

    cache_stored: bool
    cache_hit: bool
    cache_status: str

    answer_quality_evaluation: dict | None
    retrieval_evaluation: dict | None

    retrieval_seconds: float
    generation_seconds: float

    relevant: bool
    grounded: bool
    answer_relevant: bool
    graph_extraction_error: bool
    grading_failed: bool

    retry_count: int
    retrieval_retry_count: int
    grounding_retry_count: int
    rewrite_reason: str

    errors: list[str]

    # Pinned corpus identity for the complete request lifecycle.
    corpus_generation: str
    corpus_version: str


# pylint: disable=too-many-instance-attributes
class RAGNodes:
    """Provide dependency-injected processing nodes for LangGraph."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        vector_store,
        graph_store,
        semantic_cache=None,
        llm=None,
        keyword_store=None,
        control_llm=None,
        answer_llm=None,
        graph_llm=None,
        evaluation_llm=None,
    ) -> None:
        """Initialize RAG nodes with independently configurable LLM clients."""
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.graph_store = graph_store
        self.semantic_cache = semantic_cache

        self.control_llm = (
            control_llm
            if control_llm is not None
            else llm if llm is not None
            else create_chat_groq("control")
        )

        self.answer_llm = (
            answer_llm
            if answer_llm is not None
            else llm if llm is not None
            else create_chat_groq("answer")
        )

        self.graph_llm = (
            graph_llm
            if graph_llm is not None
            else llm if llm is not None
            else create_chat_groq("graph")
        )

        self.evaluation_llm = (
            evaluation_llm
            if evaluation_llm is not None
            else llm if llm is not None
            else create_chat_groq("evaluation")
        )

    @staticmethod
    def _build_document_context(
        documents: list[Document],
    ) -> tuple:
        """Build context, sources and citations from retrieved documents."""
        context_parts = []
        sources = []
        citations = []

        for index, document in enumerate(documents, start=1):
            metadata = document.metadata or {}

            filename = metadata.get("filename") or metadata.get(
                "source",
                "Unknown source",
            )
            page = metadata.get("page", metadata.get("page_number"))
            source_id = metadata.get(
                "document_id",
                f"source-{index}",
            )

            sources.append({
                "source_id": str(source_id),
                "filename": str(filename),
                "page": page,
            })
            citations.append(str(source_id))

            context_parts.append(
                f"[Source: {source_id}]\n"
                f"[File: {filename}]\n"
                f"[Page: {page}]\n"
                f"{document.page_content}"
            )

        return "\n\n".join(context_parts), sources, citations

    @staticmethod
    def _generation_search_kwargs(
        search_method,
        generation_id: str | None,
    ) -> dict:
        """Return safe generation-aware arguments for a store method."""
        if not generation_id or generation_id == "legacy":
            # Legacy indexes are addressed without a generation argument.
            return {}

        if not supports_keyword(search_method, "generation_id"):
            raise RuntimeError(
                "The requested corpus generation cannot be pinned because "
                f"{search_method!r} does not support generation_id."
            )

        return {"generation_id": generation_id}

    def _search_vectors(
        self,
        session_id: str,
        question: str,
        top_k: int,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Run vector retrieval against the requested corpus generation."""
        search_method = self.vector_store.similarity_search

        vector_kwargs = (
            {"k": top_k}
            if supports_keyword(search_method, "k")
            else {}
        )

        vector_kwargs.update(
            self._generation_search_kwargs(
                search_method,
                generation_id,
            )
        )

        return search_method(
            session_id,
            question,
            **vector_kwargs,
        )

    def _hybrid_search(
        self,
        session_id: str,
        question: str,
        top_k: int,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Run vector and keyword retrieval concurrently on one generation."""
        vector_method = self.vector_store.similarity_search
        keyword_method = self.keyword_store.keyword_search

        vector_kwargs = (
            {"k": top_k}
            if supports_keyword(vector_method, "k")
            else {}
        )
        keyword_kwargs = (
            {"k": top_k}
            if supports_keyword(keyword_method, "k")
            else {}
        )

        # Both retrieval systems must use the same pinned generation.
        vector_kwargs.update(
            self._generation_search_kwargs(
                vector_method,
                generation_id,
            )
        )
        keyword_kwargs.update(
            self._generation_search_kwargs(
                keyword_method,
                generation_id,
            )
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            vector_future = executor.submit(
                vector_method,
                session_id,
                question,
                **vector_kwargs,
            )
            keyword_future = executor.submit(
                keyword_method,
                session_id,
                question,
                **keyword_kwargs,
            )

            vector_results = vector_future.result()
            keyword_results = keyword_future.result()

        return reciprocal_rank_fusion(
            vector_results,
            keyword_results,
            k=60,
            limit=top_k,
        )

    def retrieve(self, state: RAGState) -> dict:
        """Retrieve session-specific documents using the pinned generation."""
        session_id = state["session_id"]

        question = state.get(
            "retrieval_query",
            state.get("original_question", state["question"]),
        )
        top_k = get_settings().retrieval_top_k

        # Captured once by run_rag and retained through retries and extraction.
        generation_id = state.get("corpus_generation")

        if self.keyword_store is None:
            documents = self._search_vectors(
                session_id,
                question,
                top_k,
                generation_id=generation_id,
            )
        else:
            documents = self._hybrid_search(
                session_id,
                question,
                top_k,
                generation_id=generation_id,
            )

        context, sources, citations = self._build_document_context(
            documents
        )

        return {
            "documents": documents,
            "retrieved_documents": documents,
            "context": context,
            "retrieved_count": len(documents),
            "retrieved_context": context,
            "sources": sources,
            "citations": citations,
            "graph_data": EMPTY_GRAPH,
            "graph_context": "",
            "cache_hit": False,
            "grading_failed": False,
            "relevant": False,
        }

    @staticmethod
    def _can_store_cache(state: RAGState) -> bool:
        """Return whether the answer is safe and suitable for caching."""
        return all((
            state.get("relevant", False),
            bool(state.get("context", "").strip()),
            state.get("grounded", False),
            state.get("answer_relevant", False),
            not state.get("grading_failed", False),
        ))

    def store_cache(self, state: RAGState) -> dict:
        """Store validated answers under the request's pinned corpus version."""
        if (
            self.semantic_cache is None
            or not self._can_store_cache(state)
        ):
            return {"cache_stored": False}

        response = {
            "answer": state.get("answer", ""),
            "sources": state.get("sources", []),
            "citations": state.get("citations", []),
            "context": state.get("context", ""),
            "retrieved_count": state.get("retrieved_count", 0),
            "graph_context": state.get("graph_context", ""),
            "graph_data": state.get("graph_data", EMPTY_GRAPH),
        }

        try:
            corpus_version = state.get("corpus_version")

            if not corpus_version:
                corpus_version = _get_corpus_version(
                    self.semantic_cache,
                    state["session_id"],
                )

            cache_kwargs = {}

            if (
                corpus_version
                and supports_keyword(
                    self.semantic_cache.store,
                    "corpus_version",
                )
            ):
                cache_kwargs["corpus_version"] = corpus_version

            original_question = state.get(
                "original_question",
                state["question"],
            )

            cache_id = self.semantic_cache.store(
                state["session_id"],
                original_question,
                response,
                **cache_kwargs,
            )

            if not cache_id:
                logger.warning(
                    "Semantic cache did not return a cache ID for session %s.",
                    state["session_id"],
                )
                return {"cache_stored": False}

            logger.info(
                "Semantic cache storage completed for session %s "
                "using corpus version %s.",
                state["session_id"],
                corpus_version,
            )

            return {"cache_stored": True}

        except CACHE_ERRORS:
            logger.exception("Semantic cache storage failed.")
            return {"cache_stored": False}

    def cache_lookup(self, state: RAGState) -> dict:
        """Look up a cached answer using the request's pinned corpus version."""
        if self.semantic_cache is None:
            return {
                "cache_hit": False,
                "cache_status": "DISABLED",
            }

        try:
            corpus_version = state.get("corpus_version")

            if not corpus_version:
                corpus_version = _get_corpus_version(
                    self.semantic_cache,
                    state["session_id"],
                )

            cache_kwargs = {}

            if (
                corpus_version
                and supports_keyword(
                    self.semantic_cache.lookup,
                    "corpus_version",
                )
            ):
                cache_kwargs["corpus_version"] = corpus_version

            original_question = state.get(
                "original_question",
                state["question"],
            )

            cached_response = self.semantic_cache.lookup(
                state["session_id"],
                original_question,
                **cache_kwargs,
            )

            if not cached_response:
                logger.info(
                    "Semantic cache MISS for session %s "
                    "using corpus version %s",
                    state["session_id"],
                    corpus_version,
                )
                return {
                    "cache_hit": False,
                    "cache_status": "MISS",
                }

            logger.info(
                "Semantic cache HIT for session %s "
                "using corpus version %s",
                state["session_id"],
                corpus_version,
            )

            return {
                **cached_response,
                "cache_hit": True,
                "cache_status": "HIT",
            }

        except CACHE_ERRORS:
            logger.exception("Semantic cache lookup failed.")
            return {
                "cache_hit": False,
                "cache_status": "ERROR",
            }

    def _grade_document_relevance(
        self,
        question: str,
        document: Document,
    ) -> dict:
        """Evaluate one document against the retrieval query."""
        response = invoke_prompt(
            DOCUMENT_GRADER_PROMPT,
            self.control_llm,
            {
                "question": question,
                "document": document.page_content,
            },
        )

        return _parse_json(_message_text(response))

    def grade_documents(self, state: RAGState) -> dict:
        """Grade retrieved documents and distinguish grading failures."""
        question = state.get(
            "retrieval_query",
            state.get("original_question", state["question"]),
        )
        relevant_documents = []
        errors = list(state.get("errors", []))
        grading_failed = False

        for document in state.get("documents", []):
            try:
                result = self._grade_document_relevance(
                    question,
                    document,
                )

                if str(result.get("score", "")).strip().lower() == "yes":
                    relevant_documents.append(document)

            except LLM_ERRORS:
                grading_failed = True
                logger.exception(
                    "Document relevance grading failed."
                )
                errors.append(
                    "Document relevance grading failed."
                )

        if grading_failed:
            context, sources, citations = self._build_document_context(
                relevant_documents
            )

            return {
                "documents": relevant_documents,
                "context": context,
                "sources": sources,
                "citations": citations,
                "relevant": False,
                "grading_failed": True,
                "errors": errors,
            }

        context, sources, citations = self._build_document_context(
            relevant_documents
        )

        return {
            "documents": relevant_documents,
            "context": context,
            "sources": sources,
            "citations": citations,
            "relevant": bool(relevant_documents),
            "grading_failed": False,
            "errors": errors,
        }

    def generate(self, state: RAGState) -> dict:
        """Generate an answer using validated document context only."""
        context = state.get("context", "")

        if (
            not state.get("relevant", False)
            or not context.strip()
            or state.get("grading_failed", False)
        ):
            logger.warning(
                "Answer generation blocked because relevant evidence "
                "is unavailable. session_id=%s",
                state.get("session_id"),
            )

            return {
                "answer": (
                    "I couldn't find sufficiently relevant information "
                    "in the uploaded documents to answer this question. "
                    "Please try rephrasing the question or check whether "
                    "the relevant information is present in the documents."
                ),
                "grounded": False,
                "answer_relevant": False,
            }

        original_question = state.get(
            "original_question",
            state["question"],
        )

        response = invoke_prompt(
            RAG_PROMPT,
            self.answer_llm,
            {
                "question": original_question,
                "context": context,
                "chat_history": state.get("chat_history", ""),
            },
        )

        return {"answer": _message_text(response)}

    def grade_hallucination(self, state: RAGState) -> dict:
        """Check whether the generated answer is grounded in documents."""
        try:
            response = invoke_prompt(
                HALLUCINATION_GRADER_PROMPT,
                self.control_llm,
                {
                    "context": state.get("context", ""),
                    "answer": state.get("answer", ""),
                },
            )

            result = _parse_json(_message_text(response))

            grounded = (
                str(result.get("score", "")).lower() == "yes"
            )

            logger.info(
                "Answer grounding decision: grounded=%s, session_id=%s",
                grounded,
                state.get("session_id"),
            )
            return {"grounded": grounded}

        except LLM_ERRORS:
            logger.exception("Hallucination grading failed.")
            return {"grounded": False}

    def grade_answer(self, state: RAGState) -> dict:
        """Check whether the answer addresses the original user question."""
        try:
            original_question = state.get(
                "original_question",
                state["question"],
            )

            response = invoke_prompt(
                ANSWER_GRADER_PROMPT,
                self.evaluation_llm,
                {
                    "question": original_question,
                    "answer": state.get("answer", ""),
                },
            )

            result = _parse_json(_message_text(response))

            score = str(result.get("score", "")).strip().lower()
            relevant = score == "yes"
            reason = result.get("reason", "No reason provided.")

            logger.info(
                "Answer relevance decision: answer_relevant=%s, "
                "reason=%s, session_id=%s",
                relevant,
                reason,
                state.get("session_id"),
            )

            return {"answer_relevant": relevant}

        except LLM_ERRORS:
            logger.exception("Answer relevance grading failed.")
            return {"answer_relevant": False}

    def rewrite_question(self, state: RAGState) -> dict:
        """Rewrite the retrieval query using stage-specific retry counters."""
        current_query = state.get(
            "retrieval_query",
            state.get("original_question", state["question"]),
        )

        response = invoke_prompt(
            QUESTION_REWRITE_PROMPT,
            self.control_llm,
            {
                "question": current_query,
                "chat_history": state.get("chat_history", ""),
            },
        )

        rewritten = _message_text(response).strip()

        if not rewritten:
            rewritten = current_query

        rewrite_reason = state.get("rewrite_reason", "retrieval")

        result = {
            "retrieval_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
        }

        if rewrite_reason == "grounding":
            result["grounding_retry_count"] = (
                state.get("grounding_retry_count", 0) + 1
            )
        else:
            result["retrieval_retry_count"] = (
                state.get("retrieval_retry_count", 0) + 1
            )

        return result

    def _create_graph_extractor(self) -> GraphExtractor:
        """Create the graph extraction service using existing dependencies."""
        return GraphExtractor(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            graph_llm=self.graph_llm,
            build_document_context=self._build_document_context,
        )

    def extract_graph(self, state: RAGState) -> dict:
        """Extract and store a question-focused graph after answer validation."""
        return self._create_graph_extractor().extract_graph(state)
