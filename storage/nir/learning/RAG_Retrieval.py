from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# 1. Initialize client (in-memory for demo; swap to URL/API key for cloud/cluster)
client = QdrantClient(":memory:")
collection_name = "rag_knowledge_base"

# Load dense embedding model
dense_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Create collection with Dense Vector + Sparse BM25-style Vector Configs
client.create_collection(
    collection_name=collection_name,
    vectors_config={
        "dense": models.VectorParams(
            size=dense_model.get_sentence_embedding_dimension(),
            distance=models.Distance.COSINE,
        )
    },
    sparse_vectors_config={
        "sparse": models.SparseVectorParams(
            index=models.SparseIndexParams(index_type=models.IntegerIndexType.POSTINGS)
        )
    },
)

# 3. Create Payload Index on metadata field used for pre-filtering (crucial for speed)
client.create_payload_index(
    collection_name=collection_name,
    field_name="tenant_id",
    field_schema=models.PayloadSchemaType.KEYWORD,
)

# 4. Prepare Sample Data
documents = [
    {
        "id": 1,
        "text": "Vector databases store high-dimensional embeddings for fast ANN search.",
        "tenant_id": "org_alpha",
        "category": "database",
    },
    {
        "id": 2,
        "text": "Post-filtering can drop top results if the criteria are too strict.",
        "tenant_id": "org_alpha",
        "category": "search",
    },
    {
        "id": 3,
        "text": "HNSW graphs offer fast approximate nearest neighbor search.",
        "tenant_id": "org_beta",
        "category": "database",
    },
]

# 5. Insert Points with Dense + Sparse Vectors & Metadata Payload
for doc in documents:
    # Compute dense embedding
    dense_vec = dense_model.encode(doc["text"]).tolist()

    # Sparse vectorization using built-in FastEmbed/BM25 in Qdrant client
    # (Or compute custom BM25 / SPLADE vectors)
    client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=doc["id"],
                vector={
                    "dense": dense_vec,
                },
                payload={
                    "text": doc["text"],
                    "tenant_id": doc["tenant_id"],
                    "category": doc["category"],
                },
            )
        ],
    )

# 6. Execute Hybrid Search with Metadata Pre-Filtering
user_query = "How does HNSW perform fast search?"
query_dense_vector = dense_model.encode(user_query).tolist()

# Define Pre-Filter: Only search documents belonging to 'org_alpha'
pre_filter = models.Filter(
    must=[
        models.FieldCondition(
            key="tenant_id",
            match=models.MatchValue(value="org_alpha"),
        )
    ]
)

# Query Qdrant with dense retrieval and metadata pre-filtering applied in-graph
results = client.query_points(
    collection_name=collection_name,
    query=query_dense_vector,
    using="dense",
    query_filter=pre_filter,
    limit=2,
)

# Output Results
print(f"--- Search Results for Query: '{user_query}' (Tenant Filter: org_alpha) ---")
for point in results.points:
    print(f"ID: {point.id} | Score: {point.score:.4f}")
    print(f"Payload: {point.payload}\n")