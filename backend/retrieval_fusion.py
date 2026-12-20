
"""Rank fusion utilities for hybrid retrieval."""

import hashlib

from langchain_core.documents import Document


def reciprocal_rank_fusion(
    vector_results: list[Document],
    keyword_results: list[Document],
    k: int = 60,
    limit: int | None = None,
) -> list[Document]:
    """Combine ranked retrieval results using Reciprocal Rank Fusion."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("RRF k must be a positive integer.")

    if limit is not None and (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    fused_scores = {}
    documents_by_id = {}
    insertion_order = {}

    for result_list in (vector_results, keyword_results):
        for rank, document in enumerate(result_list, start=1):
            metadata = document.metadata or {}
            document_id = metadata.get("document_id")

            if document_id:
                key = str(document_id)
            else:
                key = hashlib.sha256(
                    document.page_content.encode("utf-8")
                ).hexdigest()

            if key not in fused_scores:
                fused_scores[key] = 0.0
                documents_by_id[key] = document
                insertion_order[key] = len(insertion_order)

            fused_scores[key] += 1.0 / (k + rank)

    ordered_ids = sorted(
        fused_scores,
        key=lambda item: (
            -fused_scores[item],
            insertion_order[item],
        ),
    )

    if limit is not None:
        ordered_ids = ordered_ids[:limit]

    return [
        documents_by_id[document_id]
        for document_id in ordered_ids
    ]
