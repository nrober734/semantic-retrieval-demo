.PHONY: weaviator-launch weaviator-destroy weaviator-status weaviator-forward weaviator-demo

weaviator-launch: ## Create k3d cluster and deploy Weaviate
	@./scripts/setup-k3d.sh

weaviator-destroy: ## Tear down the k3d cluster
	@echo ">> Destroying k3d cluster 'weaviator'..."
	@k3d cluster delete weaviator

weaviator-status: ## Show Weaviate pod status
	@kubectl get pods -n weaviate -o wide

weaviator-forward: ## Port-forward Weaviate HTTP + gRPC
	kubectl port-forward -n weaviate svc/weaviate 8080:8080 50051:50051

weaviator-demo: ## Run the indexing + ColBERT retrieval demo
	python weaviator.py
