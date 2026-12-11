# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# Auto Ontology image build / publish helpers
# ---------------------------------------------------------------------------
# These targets wrap the `docker buildx build` invocations needed to build
# the backend and frontend images and (optionally) push them to NVIDIA's NGC
# container registry. See `helm/auto-ontology/README.md` for the full deploy story;
# this file only covers building and publishing the images.
#
# Common flow (one-time):
#
#   docker login nvcr.io                       # or: make login NGC_TOKEN=...
#   make build  REGISTRY=nvcr.io/<org>/<team>  # local builds (single arch)
#   make publish REGISTRY=nvcr.io/<org>/<team> # multi-arch push
#
# Variables (override on the command line):
#
#   REGISTRY        Full nvcr.io path, e.g. nvcr.io/nvidian/sw-auto-ontology
#                   (required for `publish*` targets)
#   TAG             Image tag. Defaults to `git describe`.
#   PYTHON_API_URL  Backend URL baked into the frontend's Next.js rewrites
#                   at build time. Defaults to http://auto-ontology:3001
#                   (matches the in-cluster service the helm chart creates).
#   PLATFORMS       Comma-separated platforms for multi-arch publish.
#                   Defaults to linux/amd64,linux/arm64.
# ---------------------------------------------------------------------------

REGISTRY       ?=
TAG            ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
PYTHON_API_URL ?= http://auto-ontology:3001
PLATFORMS      ?= linux/amd64,linux/arm64

BACKEND_IMAGE  := auto-ontology
FRONTEND_IMAGE := auto-ontology-frontend

# --tag prefix. Plain image name when REGISTRY is empty (local builds);
# fully-qualified when REGISTRY is set (publish builds).
ifeq ($(REGISTRY),)
  BACKEND_REF  := $(BACKEND_IMAGE):$(TAG)
  FRONTEND_REF := $(FRONTEND_IMAGE):$(TAG)
else
  BACKEND_REF  := $(REGISTRY)/$(BACKEND_IMAGE):$(TAG)
  FRONTEND_REF := $(REGISTRY)/$(FRONTEND_IMAGE):$(TAG)
endif

.PHONY: help login builder build build build-frontend \
        publish publish publish-frontend

help:
	@echo "Auto Ontology image targets:"
	@echo "  make build               Build both images locally (host arch only)"
	@echo "  make build       Build backend image locally"
	@echo "  make build-frontend      Build frontend image locally"
	@echo "  make publish             Build + push both images (multi-arch)"
	@echo "  make publish     Build + push backend image"
	@echo "  make publish-frontend    Build + push frontend image"
	@echo "  make login NGC_TOKEN=... docker login nvcr.io via NGC API token"
	@echo ""
	@echo "Schema targets (backend owns the \`auto_ontology\` schema; Prisma owns \`public\`):"
	@echo "  make migrate             Apply Alembic migrations (alembic upgrade head)"
	@echo "  make migrate-check       Fail if the schema has drifted from the metadata"
	@echo "  make migrate-revision m=\"...\"  Autogenerate a revision from auto_ontology/dal/schema.py"
	@echo
	@echo "Laptop targets (docs/laptop.md): models on the host, Claude via your login:"
	@echo "  make laptop-models       Pull the embedding model, download the reranker"
	@echo "  make reranker            Run the reranker on the host (foreground)"
	@echo "  make bridge              Run claude_bridge on the host (foreground)"
	@echo "  make laptop-up           Check the three model servers, then start the stack"
	@echo "  make laptop-down         Stop the stack"
	@echo
	@echo "Required for publish*: REGISTRY=nvcr.io/<org>/<team>"
	@echo "Current REGISTRY=$(REGISTRY) TAG=$(TAG)"

login:
	@if [ -z "$(NGC_TOKEN)" ]; then \
	  echo "Usage: make login NGC_TOKEN=<your NGC API token>"; \
	  echo "Get a token at https://ngc.nvidia.com/setup/api-key"; \
	  exit 2; \
	fi
	@echo "$(NGC_TOKEN)" | docker login nvcr.io --username '$$oauthtoken' --password-stdin

# Ensure a docker-container builder exists for multi-arch builds.
builder:
	@docker buildx inspect auto-ontology-builder >/dev/null 2>&1 \
	  || docker buildx create --name auto-ontology-builder --driver docker-container --use
	@docker buildx use auto-ontology-builder

build:
	docker buildx build -t $(BACKEND_REF) --load .

build-frontend:
	docker buildx build --build-arg PYTHON_API_URL=$(PYTHON_API_URL) \
	    -t $(FRONTEND_REF) --load ./frontend

build: build build-frontend

publish: require-registry builder
	docker buildx build --platform $(PLATFORMS) \
	    -t $(BACKEND_REF) --push .

publish-frontend: require-registry builder
	docker buildx build --platform $(PLATFORMS) \
	    --build-arg PYTHON_API_URL=$(PYTHON_API_URL) \
	    -t $(FRONTEND_REF) --push ./frontend

publish: publish publish-frontend

# Internal: fail fast if REGISTRY is missing on a publish target.
.PHONY: require-registry
require-registry:
	@if [ -z "$(REGISTRY)" ]; then \
	  echo "ERROR: REGISTRY is required for publish targets."; \
	  echo "       e.g. make publish REGISTRY=nvcr.io/nvidian/sw-auto-ontology"; \
	  exit 2; \
	fi

# --- Schema migrations -------------------------------------------------
# The backend owns the `auto_ontology` Postgres schema. Prisma owns `public` and migrates
# separately (frontend/prisma/migrate.sh); the two are independent.

migrate:
	uv run alembic upgrade head

# Fails when auto_ontology/dal/schema.py and the database disagree. Run this in CI:
# a schema change committed without its migration is invisible until deploy.
migrate-check:
	uv run alembic check

migrate-revision:
	@test -n "$(m)" || (echo 'usage: make migrate-revision m="what changed"' >&2; exit 2)
	uv run alembic revision --autogenerate -m "$(m)"

.PHONY: migrate migrate-check migrate-revision



# ---------------------------------------------------------------------------
# Laptop profile (docs/laptop.md): Ollama embeddings, llama.cpp reranker and
# claude_bridge run on the host; the stack runs in containers.
# ---------------------------------------------------------------------------
LAPTOP       := docker compose -f docker-compose.yml -f docker-compose.laptop.yml
EMBED_OLLAMA := embeddinggemma-2:270m-q8_0-text
RERANK_GGUF  := models/qwen3-reranker-0.6b-q8_0.gguf
RERANK_URL   := https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
ENV_VAL       = $(shell grep -E '^$(1)=' .env | tail -1 | cut -d= -f2-)

laptop-models: $(RERANK_GGUF)
	ollama pull $(EMBED_OLLAMA)

$(RERANK_GGUF):
	mkdir -p models && curl -fL -o $@ $(RERANK_URL)

reranker: $(RERANK_GGUF)
	llama-server -m $(RERANK_GGUF) --reranking --host 127.0.0.1 --port 8090 -c 4096 -ub 4096

# The bridge key and concurrency come from .env, so the stack and the bridge agree.
bridge:
	@BRIDGE_API_KEY='$(call ENV_VAL,REASONING_API_KEY)' \
	BRIDGE_CONCURRENCY='$(or $(call ENV_VAL,SEMANTIC_LLM_MAX_INFLIGHT),3)' \
	uv run claude_bridge/bridge.py

laptop-check:
	@curl -sf localhost:11434/api/version >/dev/null || { echo "Ollama is not running"; exit 1; }
	@curl -sf localhost:8090/health >/dev/null || { echo "Reranker is not running: make reranker"; exit 1; }
	@curl -sf localhost:4010/health >/dev/null || { echo "Bridge is not running: make bridge"; exit 1; }

laptop-up: laptop-check
	$(LAPTOP) up -d --build

laptop-down:
	$(LAPTOP) down

.PHONY: laptop-models reranker bridge laptop-check laptop-up laptop-down
