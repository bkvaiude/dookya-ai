# 🐳 Docker Setup — dookya-ai

Run the entire Phase 1 RAG pipeline with a single command. No version conflicts, no manual installs.

---

## What's Included

| Service | Image | Purpose |
|---|---|---|
| `qdrant` | `qdrant/qdrant:latest` | Vector database (persistent storage) |
| `rag-app` | `pytorch/pytorch:2.6.0-cuda12.4` | Python RAG pipeline with GPU support |

> **Ollama runs on your host** — it's already working and GPU passthrough for Ollama in Docker on WSL2 adds unnecessary complexity. Docker connects to it via `host.docker.internal:11434`.

---

## Prerequisites

| Requirement | Check |
|---|---|
| Docker Desktop (WSL2 backend) | `docker --version` |
| NVIDIA Container Toolkit | `nvidia-ctk --version` |
| Ollama running on host | `ollama serve` |
| Qwen3 8B pulled | `ollama pull qwen3:8b` |
| bge-m3 cached locally | `ls ~/.cache/huggingface/hub/models--BAAI--bge-m3` |

---

## Quick Start

```bash
# 1. Copy env file
cp .env.example .env

# 2. Start Ollama on host (if not already running)
ollama serve

# 3. Build and start everything
docker compose up
```

First build takes ~5 minutes (downloads the PyTorch base image). Subsequent starts are instant.

---

## Run Specific Milestones

```bash
# Full RAG pipeline (Milestone 7)
docker compose run rag-app python docs/phase-1-rag-foundations/milestone-7-full-rag-pipeline/example.py

# Retrieval only (Milestone 5)
docker compose run rag-app python docs/phase-1-rag-foundations/milestone-5-retrieval/example.py

# Interactive shell inside container
docker compose run rag-app bash
```

---

## Why This Setup — Lessons from Phase 1

Every issue we hit during Phase 1 is solved by this Docker config:

| Phase 1 Problem | Root Cause | Docker Fix |
|---|---|---|
| `CUDA initialization: driver too old` | `torch 2.12.1+cu130` needs CUDA 13.0, driver only has 12.7 | Base image `pytorch:2.6.0-cuda12.4` — correct version baked in, works with any CUDA 12.4+ driver |
| `torch.load` security block | PyTorch < 2.6 blocked `torch.load` for security | Base image ships `torch 2.6.0` — restriction never applies |
| HF Hub re-download on every run | No cache → re-downloads 4.3GB `bge-m3` every time | `~/.cache/huggingface` mounted as volume — zero re-downloads |
| `QdrantClient has no attribute 'search'` | `client.search()` removed in `qdrant-client >= 1.10.0` | Fixed in code; `requirements.txt` pins `qdrant-client==1.18.0` |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HF_HUB_OFFLINE` | `1` | Use local cache only — no HF Hub checks |
| `TRANSFORMERS_OFFLINE` | `1` | Same for transformers library |
| `HF_TOKEN` | *(empty)* | Optional — removes HF rate limits if you need to download new models |
| `QDRANT_URL` | `http://qdrant:6333` | Auto-set by compose — uses service name |
| `OLLAMA_HOST` | `http://host.docker.internal:11434` | Auto-set — points to Ollama on your host |

To download new models, temporarily set `HF_HUB_OFFLINE=0` in `.env`.

---

## Pinned Versions (`requirements.txt`)

```
qdrant-client==1.18.0
sentence-transformers==5.6.0
transformers==5.12.1
ollama==0.6.2
```

`torch 2.6.0+cu124` comes from the base image — **not** in `requirements.txt`.

---

## Data Persistence

```
docker compose down        # stops containers, data preserved
docker compose down -v     # stops + deletes qdrant_data volume (WARNING: wipes vector DB)
docker compose up          # restarts, qdrant_data volume reattaches
```

Qdrant data is stored in the named volume `dookya-qdrant-data`.

---

## File Structure

```
dookya-ai/
├── Dockerfile            ← PyTorch 2.6 + CUDA 12.4 base, installs requirements.txt
├── docker-compose.yml    ← Orchestrates qdrant + rag-app
├── requirements.txt      ← Pinned deps (no torch — comes from base image)
├── .env.example          ← Copy to .env, fill in HF_TOKEN if needed
└── .env                  ← Your local config (git-ignored)
```
