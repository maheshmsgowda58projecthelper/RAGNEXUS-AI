
"""Question-focused knowledge graph extraction and persistence."""

import logging

from langchain_core.documents import Document

from backend.graph_helpers import build_local_graph
from backend.graph_validation import (
    build_graph_context,
    count_graph_prompt_tokens,
    validate_graph_payload,
    _normalize_entity_name,
)
from backend.llm_utils import (
    invoke_prompt,
    parse_json_object,
    response_text,
)
from backend.prompts import GRAPH_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)

GRAPH_INPUT_TOKEN_BUDGET = 3000
GRAPH_CONTEXT_TOKEN_RESERVE = 1000

EMPTY_GRAPH = {
    "nodes": [],
    "relationships": [],
}


def _parse_json(text: str) -> dict:
    """Parse a JSON object returned by an LLM."""
    return parse_json_object(
        text,
        invalid_json_message="LLM response did not contain valid JSON.",
        invalid_object_message="Expected a JSON object.",
        catch_fallback_error=False,
    )


class GraphExtractor:  # pylint: disable=too-few-public-methods
    """Extract, validate, and persist question-focused graph data."""

    def __init__(
        self,
        vector_store,
        graph_store,
        graph_llm,
        build_document_context,
    ) -> None:
        """Initialize graph extraction dependencies."""
        # Retain the existing constructor interface for compatibility.
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.graph_llm = graph_llm
        self.build_document_context = build_document_context

    @staticmethod
    def _get_graph_documents(
        session_id: str,
        retrieved_documents: list[Document],
        question: str,
        generation_id: str | None = None,
    ) -> list[Document]:
        """Use only evidence chunks retrieved by the original RAG request."""
        del session_id, question, generation_id

        # Do not load all chunks from a file or perform another vector search.
        # The original retrieval is the exclusive evidence source.
        return list(retrieved_documents)

    def _write_graph(
        self,
        session_id: str,
        entities: list[dict],
        relationships: list[dict],
        documents: list[Document],
    ) -> dict:
        """Atomically write validated graph facts with document provenance."""
        if not entities:
            return EMPTY_GRAPH

        entity_ids = {
            _normalize_entity_name(entity["name"]): entity["id"]
            for entity in entities
        }

        graph_documents = []

        for document in documents:
            metadata = document.metadata or {}
            document_id = metadata.get("document_id")

            if not document_id:
                continue

            graph_documents.append({
                "document_id": str(document_id),
                "filename": str(
                    metadata.get("filename")
                    or metadata.get("source")
                    or "Unknown source"
                ),
                "page_number": metadata.get(
                    "page",
                    metadata.get("page_number"),
                ),
                "content": document.page_content,
                "file_document_id": (
                    str(metadata["file_document_id"])
                    if metadata.get("file_document_id")
                    else None
                ),
            })

        self.graph_store.write_graph(
            session_id,
            graph_documents,
            entities,
            relationships,
        )

        try:
            graph_data = self.graph_store.retrieve_subgraph(
                session_id,
                entity_ids=[entity["id"] for entity in entities],
                limit=50,
            )

            if (
                isinstance(graph_data, dict)
                and isinstance(graph_data.get("nodes"), list)
                and graph_data["nodes"]
            ):
                retrieved_entity_ids = {
                    node.get("id")
                    for node in graph_data["nodes"]
                    if isinstance(node, dict)
                }

                expected_entity_ids = {
                    entity["id"]
                    for entity in entities
                }

                if expected_entity_ids.issubset(retrieved_entity_ids):
                    return graph_data

                logger.warning(
                    "Neo4j returned an incomplete graph: expected_entities=%d, "
                    "retrieved_entities=%d. Using validated local graph fallback.",
                    len(expected_entity_ids),
                    len(retrieved_entity_ids),
                )

        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception(
                "Could not retrieve the newly written question subgraph."
            )

        return build_local_graph(
            entities,
            relationships,
            entity_ids,
        )

    @staticmethod
    def _fit_answer_to_budget(
        question: str,
        answer: str,
    ) -> str:
        """Shorten answer guidance while preserving context capacity."""
        answer = str(answer or "")

        base_tokens = count_graph_prompt_tokens(
            question,
            "",
            "",
        )

        if base_tokens >= GRAPH_INPUT_TOKEN_BUDGET:
            raise ValueError(
                "Graph question and extraction prompt exceed the input budget."
            )

        available_tokens = GRAPH_INPUT_TOKEN_BUDGET - base_tokens

        # Reserve at most half of the remaining budget for evidence.
        # This prevents the context reserve from consuming almost
        # the entire budget and eliminating answer guidance.
        context_reserve = min(
            GRAPH_CONTEXT_TOKEN_RESERVE,
            max(1, available_tokens // 2),
        )

        answer_budget = (
            GRAPH_INPUT_TOKEN_BUDGET - context_reserve
        )

        if count_graph_prompt_tokens(
            question,
            answer,
            "",
        ) <= answer_budget:
            return answer

        low = 0
        high = len(answer)

        while low < high:
            middle = (low + high + 1) // 2

            candidate = answer[:middle]

            token_count = count_graph_prompt_tokens(
                question,
                candidate,
                "",
            )

            if token_count <= answer_budget:
                low = middle
            else:
                high = middle - 1

        fitted_answer = answer[:low].rstrip()

        # Avoid ending the guidance in the middle of a word.
        if low < len(answer) and " " in fitted_answer:
            fitted_answer = fitted_answer.rsplit(" ", 1)[0]

        logger.info(
            "Graph answer guidance shortened: original_chars=%d, "
            "selected_chars=%d, base_tokens=%d, answer_budget=%d, "
            "context_reserve=%d",
            len(answer),
            len(fitted_answer),
            base_tokens,
            answer_budget,
            context_reserve,
        )

        return fitted_answer


    def _select_graph_documents(
        self,
        question: str,
        answer: str,
        documents: list[Document],
    ) -> list[Document]:
        """Select retrieved evidence chunks within the graph input budget."""
        if not documents:
            return []

        selected_documents = []

        empty_context_tokens = count_graph_prompt_tokens(
            question,
            answer,
            "",
        )

        if empty_context_tokens >= GRAPH_INPUT_TOKEN_BUDGET:
            raise ValueError(
                "Graph question and answer exceed the input token budget."
            )

        for document in documents:
            candidate_documents = selected_documents + [document]

            candidate_context, _, _ = self.build_document_context(
                candidate_documents
            )

            token_count = count_graph_prompt_tokens(
                question,
                answer,
                candidate_context,
            )

            if token_count <= GRAPH_INPUT_TOKEN_BUDGET:
                selected_documents.append(document)

        if not selected_documents:
            raise ValueError(
                "No retrieved document chunks fit the graph input budget."
            )

        selected_context, _, _ = self.build_document_context(
            selected_documents
        )

        logger.info(
            "Graph context selected: chunks=%d, estimated_input_tokens=%d, "
            "budget=%d",
            len(selected_documents),
            count_graph_prompt_tokens(
                question,
                answer,
                selected_context,
            ),
            GRAPH_INPUT_TOKEN_BUDGET,
        )

        return selected_documents

    def _invoke_and_validate_graph(
        self,
        question: str,
        answer: str,
        graph_documents: list[Document],
    ) -> tuple[list[dict], list[dict]]:
        """Invoke graph extraction and validate its evidence."""
        graph_context, _, _ = self.build_document_context(
            graph_documents,
        )

        response = invoke_prompt(
            GRAPH_EXTRACTION_PROMPT,
            self.graph_llm,
            {
                "question": question,
                "answer": answer,
                "context": graph_context,
            },
        )

        message_text = response_text(response)

        response_metadata = (
            getattr(response, "response_metadata", {}) or {}
        )
        usage_metadata = (
            getattr(response, "usage_metadata", {}) or {}
        )

        logger.info(
            "Graph extraction response metadata: finish_reason=%s, "
            "output_chars=%d, usage=%s",
            response_metadata.get("finish_reason"),
            len(message_text),
            usage_metadata,
        )

        if response_metadata.get("finish_reason") == "length":
            raise ValueError(
                "Graph extraction response was truncated by the LLM."
            )

        payload = _parse_json(message_text)

        raw_entities = payload.get("entities", [])
        raw_relationships = payload.get("relationships", [])

        if not raw_entities and not raw_relationships:
            logger.info(
                "Graph extraction returned no entities or relationships. "
                "context_chunks=%d, output_chars=%d",
                len(graph_documents),
                len(message_text),
            )

        # Do not log complete evidence excerpts from uploaded documents.
        logger.debug(
            "Graph extraction candidates: entities=%d, relationships=%d",
            len(raw_entities) if isinstance(raw_entities, list) else 0,
            (
                len(raw_relationships)
                if isinstance(raw_relationships, list)
                else 0
            ),
        )

        return validate_graph_payload(
            payload,
            graph_documents,
        )

    def _prepare_graph_extraction(
        self,
        session_id: str,
        state: dict,
    ) -> tuple[list[dict], list[dict], list[Document]]:
        """Prepare, extract, and validate question-focused graph data."""
        question = (
            state.get("original_question")
            or state["question"]
        )

        answer = state.get("answer", "")

        retrieved_documents = (
            state.get("retrieved_documents")
            or state.get("documents", [])
        )

        candidate_documents = self._get_graph_documents(
            session_id,
            retrieved_documents,
            question,
            generation_id=state.get("corpus_generation"),
        )

        # Keep the question and evidence authoritative.
        # The answer is only supplementary topic guidance.
        graph_answer = self._fit_answer_to_budget(
            question,
            answer,
        )

        graph_documents = self._select_graph_documents(
            question,
            graph_answer,
            candidate_documents,
        )

        entities, relationships = self._invoke_and_validate_graph(
            question,
            graph_answer,
            graph_documents,
        )

        return entities, relationships, graph_documents

    def extract_graph(self, state: dict) -> dict:
        """Extract and store a question-focused graph after answer validation."""
        session_id = state["session_id"]

        try:
            entities, relationships, graph_documents = (
                self._prepare_graph_extraction(
                    session_id,
                    state,
                )
            )

            if not entities:
                return {
                    "graph_data": EMPTY_GRAPH,
                    "graph_context": "",
                    "graph_extraction_error": False,
                }

            graph_data = self._write_graph(
                session_id,
                entities,
                relationships,
                graph_documents,
            )

            graph_context = build_graph_context(graph_data)

            return {
                "graph_data": graph_data,
                "graph_context": graph_context,
                "graph_extraction_error": False,
            }

        except Exception:  # pylint: disable=broad-exception-caught
            # Graph extraction is supplementary: never discard a validated
            # answer because Groq, JSON parsing, or Neo4j failed.
            logger.exception(
                "Question-time graph extraction failed for session %s.",
                session_id,
            )

            return {
                "graph_data": EMPTY_GRAPH,
                "graph_context": "",
                "graph_extraction_error": True,
            }
