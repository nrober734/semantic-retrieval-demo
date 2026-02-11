# Weaviator Demo

Local Weaviate vector database on k3d with parallel pandas indexing and ColBERT retrieval.

## Prerequisites

- Docker Desktop (running)
- kubectl
- Python 3.10+
- Homebrew (k3d will be installed automatically if missing)

## Project Structure

```
weaviator_demo/
├── Makefile
├── requirements.txt
├── weaviator.py              # indexing + retrieval demo
├── k8s/
│   ├── namespace.yaml        # weaviate namespace
│   ├── configmap.yaml        # weaviate server configuration
│   ├── statefulset.yaml      # weaviate statefulset (v1.28.4)
│   ├── service.yaml          # clusterIP + headless services
│   └── pvc.yaml              # persistent volume claim
└── scripts/
    └── setup-k3d.sh          # cluster creation & manifest deployment
```

## Quick Start

1. Start Docker Desktop

2. Launch the cluster and deploy Weaviate:

```bash
make weaviator-launch
```

3. In a separate terminal, port-forward both HTTP and gRPC:

```bash
make weaviator-forward
```

4. Install Python dependencies and run the demo:

```bash
pip install -r requirements.txt
make weaviator-demo
```

## What the Demo Does

`weaviator.py` runs through five steps:

1. **Build a DataFrame** of 10 sample documents (AI/ML topics)
2. **Compute dense embeddings** using `sentence-transformers` (`all-MiniLM-L6-v2`)
3. **Parallel Weaviate indexing** — splits the DataFrame into chunks and indexes
   them concurrently using `multiprocessing.Pool` with a pandas UDF
4. **Build a ColBERT index** using RAGatouille (`colbert-ir/colbertv2.0`)
5. **Query both systems** side-by-side to compare results:
   - **Dense retrieval** (Weaviate) — single-vector cosine similarity
   - **Late-interaction retrieval** (ColBERT) — per-token MaxSim scoring

## Dense vs ColBERT Retrieval

| | Dense (Weaviate) | ColBERT |
|---|---|---|
| Encoding | query → 1 vector, doc → 1 vector | query → N token vectors, doc → M token vectors |
| Scoring | cosine similarity | sum of max-similarities (MaxSim) |
| Strength | fast, scalable | fine-grained token-level matching |
| Trade-off | may average away detail | larger index, slower queries |

## Makefile Targets

| Target | Description |
|---|---|
| `make weaviator-launch` | Create k3d cluster and deploy Weaviate |
| `make weaviator-destroy` | Delete the k3d cluster |
| `make weaviator-status` | Show Weaviate pod status |
| `make weaviator-forward` | Port-forward Weaviate HTTP (8080) + gRPC (50051) |
| `make weaviator-demo` | Run the indexing + ColBERT retrieval demo |

## Weaviate Endpoints

| Protocol | Port | Endpoint |
|---|---|---|
| HTTP | 8080 | `/v1/meta`, `/v1/schema`, `/v1/objects` |
| gRPC | 50051 | Used by Weaviate client libraries |
