from sentence_transformers import CrossEncoder

# 1. Initialize Cross-Encoder Model (Run once at startup)
# Popular open-source rerankers:
# - BAAI/bge-reranker-base / BAAI/bge-reranker-large
# - ms-marco-MiniLM-L-6-v2
reranker = CrossEncoder("BAAI/bge-reranker-base")


def rerank_retrieved_documents(
    query: str, retrieved_docs: list[dict], top_n: int = 3
) -> list[dict]:
    """Reranks retrieved candidate chunks using a Cross-Encoder model.

    Args:
        query: User query string.
        retrieved_docs: List of dicts returned from Vector DB containing metadata/text.
        top_n: Number of highest-scoring documents to return for LLM context.

    Returns:
        List of candidate dicts sorted by reranker score in descending order.
    """
    if not retrieved_docs:
        return []

    # Prepare pair tuples for the Cross-Encoder: (query, candidate_text)
    query_doc_pairs = [(query, doc["text"]) for doc in retrieved_docs]

    # Compute joint attention scores across query-document pairs
    scores = reranker.predict(query_doc_pairs)

    # Attach reranker scores to document payloads
    for doc, score in zip(retrieved_docs, scores):
        doc["rerank_score"] = float(score)

    # Sort candidates by rerank score in descending order
    reranked_docs = sorted(
        retrieved_docs, key=lambda x: x["rerank_score"], reverse=True
    )

    # Return top N reranked candidates
    return reranked_docs[:top_n]


# ---------------------------------------------------------
# Example Usage
# ---------------------------------------------------------

query = "How does HNSW handle approximate nearest neighbor search?"

# Simulated Top-K (K=5) candidates retrieved from Vector DB (Bi-Encoder search)
vector_db_candidates = [
    {
        "id": 101,
        "text": "Post-filtering can discard results if criteria are strict.",
        "vector_score": 0.78,
    },
    {
        "id": 102,
        "text": "HNSW constructs a multi-layer graph to efficiently navigate high-dimensional vector spaces for fast ANN search.",
        "vector_score": 0.76,
    },
    {
        "id": 103,
        "text": "Cosine similarity measures the angle between two vectors.",
        "vector_score": 0.72,
    },
    {
        "id": 104,
        "text": "Hierarchical Navigable Small World graphs optimize retrieval recall by dynamic edge creation.",
        "vector_score": 0.70,
    },
    {
        "id": 105,
        "text": "Vector databases store embeddings for generative AI.",
        "vector_score": 0.68,
    },
]

# Run Reranking step (Reduce top 5 candidates to top 2 context chunks)
top_reranked_docs = rerank_retrieved_documents(
    query=query, retrieved_docs=vector_db_candidates, top_n=2
)

# Print Final Reranked Context Chunks
print(f"Query: '{query}'\n")
print(
    f"{'Rank':<5} | {'Doc ID':<8} | {'Rerank Score':<12} | {'Vector Score':<12} | Text Snippet"
)
print("-" * 85)

for rank, doc in enumerate(top_reranked_docs, 1):
    print(
        f"{rank:<5} | {doc['id']:<8} | {doc['rerank_score']:<12.4f} | {doc['vector_score']:<12.4f} | {doc['text'][:50]}..."
    )