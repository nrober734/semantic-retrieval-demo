#!/usr/bin/env bash
set -euo pipefail

CLUSTER_NAME="weaviator"
K8S_DIR="$(cd "$(dirname "$0")/../k8s" && pwd)"
HTTP_PORT=8080
GRPC_PORT=50051

echo "=== Weaviator k3d Cluster Setup ==="

# ── Check Docker ──────────────────────────────────────────────
if ! docker info &>/dev/null; then
  echo "ERROR: Docker is not running. Please start Docker and try again."
  exit 1
fi

# ── Install k3d if missing ────────────────────────────────────
if ! command -v k3d &>/dev/null; then
  echo ">> k3d not found — installing..."
  if command -v brew &>/dev/null; then
    brew install k3d
  else
    curl -s https://raw.githubusercontent.com/k3d-io/k3d/main/install.sh | bash
  fi
fi
echo ">> k3d version: $(k3d version | head -1)"

# ── Create cluster (skip if exists) ──────────────────────────
if k3d cluster list | grep -q "$CLUSTER_NAME"; then
  echo ">> Cluster '$CLUSTER_NAME' already exists — skipping creation."
else
  echo ">> Creating k3d cluster '$CLUSTER_NAME'..."
  k3d cluster create "$CLUSTER_NAME" \
    --port "${HTTP_PORT}:8080@loadbalancer" \
    --port "${GRPC_PORT}:50051@loadbalancer" \
    --wait
fi

# ── Point kubectl at the cluster ──────────────────────────────
echo ">> Switching kubectl context..."
kubectl config use-context "k3d-${CLUSTER_NAME}"

# ── Deploy Weaviate manifests ─────────────────────────────────
echo ">> Applying Weaviate manifests from ${K8S_DIR}..."
kubectl apply -f "${K8S_DIR}/namespace.yaml"
kubectl apply -f "${K8S_DIR}/configmap.yaml"
kubectl apply -f "${K8S_DIR}/statefulset.yaml"
kubectl apply -f "${K8S_DIR}/service.yaml"

# ── Wait for rollout ─────────────────────────────────────────
echo ">> Waiting for Weaviate to become ready (timeout 120s)..."
kubectl rollout status statefulset/weaviate -n weaviate --timeout=120s

echo ""
echo "=== Weaviator is live! ==="
echo "  HTTP : http://localhost:${HTTP_PORT}/v1"
echo "  gRPC : localhost:${GRPC_PORT}"
echo ""
echo "Quick check:"
echo "  curl http://localhost:${HTTP_PORT}/v1/meta"
