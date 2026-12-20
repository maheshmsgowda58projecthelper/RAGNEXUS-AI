
"""Benchmark MiniLM embedding models for the Self-RAG project."""

import time

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers import util


MODELS = {
    "MiniLM-L3": "sentence-transformers/paraphrase-MiniLM-L3-v2",
    "MiniLM-L6": "sentence-transformers/all-MiniLM-L6-v2",
}

QUESTION_PAIRS = [
    # Positive pairs: same meaning
    (
        "What is my academic education?",
        "Tell me about my educational qualifications.",
        True,
    ),
    (
        "Which certificates have I completed?",
        "List my completed certifications.",
        True,
    ),
    (
        "What is my work experience?",
        "Describe my professional experience.",
        True,
    ),
    (
        "Explain my machine learning projects.",
        "Tell me about my projects in machine learning.",
        True,
    ),
    (
        "Which programming languages do I know?",
        "What coding languages am I familiar with?",
        True,
    ),

    # Negative pairs: different meaning
    (
        "What is my academic education?",
        "What is the weather forecast today?",
        False,
    ),
    (
        "Which certificates have I completed?",
        "How do I configure a Redis server?",
        False,
    ),
    (
        "What is my work experience?",
        "Explain the theory of quantum physics.",
        False,
    ),
    (
        "Explain my machine learning projects.",
        "How can I cook vegetable biryani?",
        False,
    ),
    (
        "Which programming languages do I know?",
        "What are the symptoms of a common cold?",
        False,
    ),
]


def benchmark_model(model_name, model_id):
    """Evaluate semantic similarity and embedding speed."""
    print(f"\nLoading {model_name}: {model_id}")

    model = SentenceTransformer(
        model_id,
        model_kwargs={"token": False},
    )

    positive_scores = []
    negative_scores = []

    start_time = time.perf_counter()

    for question_a, question_b, is_positive in QUESTION_PAIRS:
        embeddings = model.encode(
            [question_a, question_b],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

        similarity = util.cos_sim(
            embeddings[0],
            embeddings[1],
        ).item()

        if is_positive:
            positive_scores.append(similarity)
        else:
            negative_scores.append(similarity)

    elapsed = time.perf_counter() - start_time

    print(f"Embedding dimensions: {model.get_embedding_dimension()}")
    print(f"Positive average similarity: {np.mean(positive_scores):.4f}")
    print(f"Negative average similarity: {np.mean(negative_scores):.4f}")
    print(
        "Similarity separation: "
        f"{np.mean(positive_scores) - np.mean(negative_scores):.4f}"
    )
    print(f"Benchmark time: {elapsed:.4f} seconds")

    return {
        "positive": float(np.mean(positive_scores)),
        "negative": float(np.mean(negative_scores)),
        "separation": float(
            np.mean(positive_scores) - np.mean(negative_scores)
        ),
        "time": elapsed,
    }


def main():
    """Run and compare both embedding models."""
    results = {}

    for name, model_id in MODELS.items():
        results[name] = benchmark_model(name, model_id)

    print("\n" + "=" * 65)
    print("FINAL EMBEDDING MODEL COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<30}"
        f"{'MiniLM-L3':>15}"
        f"{'MiniLM-L6':>15}"
    )

    for metric, label in [
        ("positive", "Positive similarity"),
        ("negative", "Negative similarity"),
        ("separation", "Similarity separation"),
        ("time", "Benchmark time (seconds)"),
    ]:
        print(
            f"{label:<30}"
            f"{results['MiniLM-L3'][metric]:>15.4f}"
            f"{results['MiniLM-L6'][metric]:>15.4f}"
        )


if __name__ == "__main__":
    main()
