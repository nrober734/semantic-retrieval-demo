#!/usr/bin/env python3
"""
weaviator.py
============
Parallel Weaviate indexing via pandas multiprocessing UDFs
+ ColBERT late-interaction retrieval via RAGatouille.

Prerequisites
-------------
  kubectl port-forward -n weaviate svc/weaviate 8080:8080 50051:50051 &
  pip install -r requirements.txt

Usage
-----
  python weaviator.py
"""

import os
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery
from sentence_transformers import SentenceTransformer
from ragatouille import RAGPretrainedModel

# ── Configuration ─────────────────────────────────────────────

WEAVIATE_HOST = os.environ.get("WEAVIATE_HOST", "localhost")
WEAVIATE_HTTP_PORT = int(os.environ.get("WEAVIATE_HTTP_PORT", "8080"))
WEAVIATE_GRPC_PORT = int(os.environ.get("WEAVIATE_GRPC_PORT", "50051"))
COLLECTION_NAME = "Document"
ENCODER_MODEL = "all-MiniLM-L6-v2"
COLBERT_MODEL = "colbert-ir/colbertv2.0"
COLBERT_INDEX_NAME = "weaviator_docs"

# ── Sample Documents ──────────────────────────────────────────

SAMPLE_DOCS = [
    {
        "title": "Introduction to Vector Databases",
        "content": (
            "Vector databases store data as high-dimensional vectors, enabling "
            "similarity search at scale. They power modern AI applications like "
            "recommendation engines, image retrieval, and semantic text search. "
            "Popular options include Weaviate, Pinecone, Milvus, and Qdrant."
        ),
    },
    {
        "title": "Understanding Transformer Architecture",
        "content": (
            "The Transformer architecture relies on self-attention mechanisms to "
            "process sequences in parallel, replacing recurrent neural networks. "
            "Introduced in 'Attention Is All You Need', it forms the backbone of "
            "models like BERT, GPT, and T5."
        ),
    },
    {
        "title": "Kubernetes Container Orchestration",
        "content": (
            "Kubernetes automates deployment, scaling, and management of "
            "containerized applications. It organizes containers into pods, "
            "manages networking through services, and maintains desired state "
            "via controllers like Deployments and StatefulSets."
        ),
    },
    {
        "title": "ColBERT Late Interaction Retrieval",
        "content": (
            "ColBERT independently encodes queries and documents into "
            "fine-grained token-level representations, then scores them using a "
            "MaxSim operator. This late-interaction approach achieves high "
            "retrieval quality while remaining computationally practical compared "
            "to full cross-encoder reranking."
        ),
    },
    {
        "title": "Embedding Models for Semantic Search",
        "content": (
            "Embedding models like Sentence-BERT and all-MiniLM convert text "
            "into dense vector representations that capture semantic meaning. "
            "These fixed-size embeddings enable cosine-similarity search where "
            "results match meaning rather than exact keywords."
        ),
    },
    {
        "title": "Retrieval-Augmented Generation",
        "content": (
            "RAG combines information retrieval with language model generation. "
            "A retriever fetches relevant documents from a knowledge base, and a "
            "generator produces answers conditioned on both the query and the "
            "retrieved context, reducing hallucination."
        ),
    },
    {
        "title": "Graph Neural Networks",
        "content": (
            "Graph Neural Networks operate on graph-structured data, learning "
            "node representations by aggregating information from neighbors. "
            "Variants like GCN, GAT, and GraphSAGE are used in social network "
            "analysis, molecular property prediction, and recommendations."
        ),
    },
    {
        "title": "Data Lakehouse Architecture",
        "content": (
            "The data lakehouse merges the flexibility of data lakes with the "
            "reliability of data warehouses. It supports ACID transactions, "
            "schema enforcement, and both structured and unstructured data via "
            "technologies like Delta Lake, Apache Iceberg, and Apache Hudi."
        ),
    },
    {
        "title": "Approximate Nearest Neighbor Search",
        "content": (
            "ANN algorithms like HNSW, IVF, and product quantization trade "
            "perfect recall for dramatically faster search in high-dimensional "
            "spaces. These methods are the backbone of scalable vector search "
            "in production systems."
        ),
    },
    {
        "title": "MLOps and Model Deployment",
        "content": (
            "MLOps applies DevOps principles to machine learning: experiment "
            "tracking, CI/CD for ML pipelines, model registries, and A/B "
            "testing. Tools like MLflow, Kubeflow, and Weights & Biases "
            "streamline the path from training to production."
        ),
    },
]

# ── Helpers ───────────────────────────────────────────────────


def get_client() -> weaviate.WeaviateClient:
    """Return a connected Weaviate v4 client."""
    return weaviate.connect_to_local(
        host=WEAVIATE_HOST,
        port=WEAVIATE_HTTP_PORT,
        grpc_port=WEAVIATE_GRPC_PORT,
    )


def setup_collection(client: weaviate.WeaviateClient) -> None:
    """Create (or recreate) the Document collection with no vectorizer."""
    if client.collections.exists(COLLECTION_NAME):
        client.collections.delete(COLLECTION_NAME)
    client.collections.create(
        name=COLLECTION_NAME,
        vectorizer_config=Configure.Vectorizer.none(),
        properties=[
            Property(name="title", data_type=DataType.TEXT),
            Property(name="content", data_type=DataType.TEXT),
            Property(name="doc_id", data_type=DataType.INT),
        ],
    )
    print(f"   Collection '{COLLECTION_NAME}' created.")


# ── Multiprocessing UDF ──────────────────────────────────────


def weaviate_index_udf(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Pandas multiprocessing UDF — each worker process opens its own
    Weaviate connection and batch-inserts a chunk of the DataFrame.

    Expects columns: title, content, doc_id, embedding (list[float]).
    Returns a results DataFrame with doc_id and status.
    """
    client = get_client()
    try:
        collection = client.collections.get(COLLECTION_NAME)
        rows_indexed = 0
        with collection.batch.fixed_size(batch_size=50) as batch:
            for _, row in chunk.iterrows():
                batch.add_object(
                    properties={
                        "title": row["title"],
                        "content": row["content"],
                        "doc_id": int(row["doc_id"]),
                    },
                    vector=row["embedding"],
                )
                rows_indexed += 1
        return pd.DataFrame(
            {"doc_id": chunk["doc_id"].values, "status": "indexed"}
        )
    finally:
        client.close()


def parallel_index(df: pd.DataFrame, n_workers: int | None = None) -> pd.DataFrame:
    """Split a DataFrame across workers and index in parallel."""
    if n_workers is None:
        n_workers = min(mp.cpu_count(), 4)

    chunks = [c for c in np.array_split(df, n_workers) if len(c) > 0]
    print(f"   Dispatching {len(df)} docs across {len(chunks)} workers ...")

    t0 = time.perf_counter()
    with mp.Pool(len(chunks)) as pool:
        result_dfs = pool.map(weaviate_index_udf, chunks)
    elapsed = time.perf_counter() - t0

    results = pd.concat(result_dfs, ignore_index=True)
    print(f"   Indexed {len(results)} docs in {elapsed:.2f}s")
    return results


# ── Weaviate Dense Vector Search ──────────────────────────────


def weaviate_search(query: str, encoder: SentenceTransformer, k: int = 3):
    """Encode query with sentence-transformers, search Weaviate by vector."""
    q_vec = encoder.encode(query).tolist()
    client = get_client()
    try:
        collection = client.collections.get(COLLECTION_NAME)
        response = collection.query.near_vector(
            near_vector=q_vec,
            limit=k,
            return_metadata=MetadataQuery(distance=True),
        )
        results = []
        for obj in response.objects:
            results.append(
                {
                    "title": obj.properties["title"],
                    "content": obj.properties["content"],
                    "distance": obj.metadata.distance,
                }
            )
        return results
    finally:
        client.close()


# ── ColBERT Retrieval ─────────────────────────────────────────


def colbert_index(df: pd.DataFrame) -> RAGPretrainedModel:
    """
    Build a ColBERT index over the document contents.

    ColBERT (Contextualized Late Interaction over BERT) differs from
    standard dense retrieval:

      Dense retrieval  : query → 1 vector,  doc → 1 vector,  cosine sim
      ColBERT          : query → N vectors (per token),
                         doc   → M vectors (per token),
                         score = sum of max similarities (MaxSim)

    The per-token granularity lets ColBERT capture fine-grained matches
    that a single vector would average away.
    """
    print("   Loading ColBERT model ...")
    rag = RAGPretrainedModel.from_pretrained(COLBERT_MODEL)
    print("   Building ColBERT index ...")
    rag.index(
        collection=df["content"].tolist(),
        document_ids=df["doc_id"].astype(str).tolist(),
        document_metadatas=df[["title"]].to_dict(orient="records"),
        index_name=COLBERT_INDEX_NAME,
        max_document_length=256,
        split_documents=False,
    )
    print("   ColBERT index ready.")
    return rag


def colbert_search(rag: RAGPretrainedModel, query: str, k: int = 3):
    """Search the ColBERT index and return ranked results."""
    return rag.search(query=query, k=k)


# ── Demo ──────────────────────────────────────────────────────


def print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def print_results(results: list[dict], source: str) -> None:
    print(f"\n  [{source}] Top results:\n")
    for i, r in enumerate(results, 1):
        title = r.get("title") or r.get("document_metadata", {}).get("title", "—")
        score_key = "distance" if "distance" in r else "score"
        score = r.get(score_key, "—")
        snippet = r.get("content", "")[:120]
        print(f"  {i}. {title}")
        print(f"     {score_key}: {score}")
        print(f"     {snippet}...")
        print()


def main() -> None:
    # ── 1. Build DataFrame ────────────────────────────────────
    print_section("1. Preparing document DataFrame")
    df = pd.DataFrame(SAMPLE_DOCS)
    df["doc_id"] = range(len(df))
    print(f"   {len(df)} documents loaded.")
    print(df[["doc_id", "title"]].to_string(index=False))

    # ── 2. Compute embeddings ─────────────────────────────────
    print_section("2. Computing dense embeddings (sentence-transformers)")
    encoder = SentenceTransformer(ENCODER_MODEL)
    embeddings = encoder.encode(df["content"].tolist(), show_progress_bar=True)
    df["embedding"] = [emb.tolist() for emb in embeddings]
    print(f"   Embedding dim: {embeddings.shape[1]}")

    # ── 3. Setup Weaviate collection ──────────────────────────
    print_section("3. Setting up Weaviate collection")
    client = get_client()
    try:
        setup_collection(client)
    finally:
        client.close()

    # ── 4. Parallel index into Weaviate ───────────────────────
    print_section("4. Indexing into Weaviate (multiprocessing UDFs)")
    index_results = parallel_index(df)
    print(index_results.to_string(index=False))

    # ── 5. Build ColBERT index ────────────────────────────────
    print_section("5. Building ColBERT index (late interaction)")
    rag = colbert_index(df)

    # ── 6. Query both systems ─────────────────────────────────
    queries = [
        "How do vector databases enable similarity search?",
        "What is the difference between ColBERT and dense retrieval?",
        "How does Kubernetes manage containers?",
    ]

    for query in queries:
        print_section(f"Query: \"{query}\"")

        print("  --- Dense retrieval (Weaviate + sentence-transformers) ---")
        print("  Single-vector cosine similarity over document embeddings.\n")
        dense_results = weaviate_search(query, encoder, k=3)
        print_results(dense_results, "Weaviate")

        print("  --- Late-interaction retrieval (ColBERT) ---")
        print("  Per-token MaxSim scoring for fine-grained matching.\n")
        colbert_results = colbert_search(rag, query, k=3)
        print_results(colbert_results, "ColBERT")


if __name__ == "__main__":
    main()
