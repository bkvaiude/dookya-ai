# Phase 1 — RAG Foundations

> **Goal**: Understand every component of a RAG (Retrieval-Augmented Generation) pipeline by building a working Bike Review RAG Assistant.

---

## What You Will Build

A system where a user can ask:

> _"What do owners complain about Hunter 350?"_

…and the system will:
1. Convert the question into an embedding (a vector)
2. Search a vector database for the most relevant review chunks
3. Pass those chunks + the question to an LLM
4. Return a grounded, factual answer

---

## Learning Objectives

By the end of Phase 1, you will understand:

| Concept | What You Will Know |
|---|---|
| Data Ingestion | How to load structured JSON product/review data |
| Chunking | How to split long text into meaningful pieces |
| Embeddings | What embeddings are and how they capture meaning |
| Vector Database | How Qdrant stores and searches vectors |
| Retrieval | How to find relevant chunks given a query |
| Prompt Construction | How to combine retrieved context with a user question |
| LLM Integration | How to call Ollama locally and get a response |

---

## Baby Steps — 7 Milestones

| Milestone | Topic | Description |
|---|---|---|
| **M1** | Data Ingestion | Load and understand bike review JSON data |
| **M2** | Chunking | Split reviews into meaningful chunks |
| **M3** | Embeddings | Generate vector representations of text |
| **M4** | Qdrant Setup | Run Qdrant and store your first vectors |
| **M5** | Retrieval | Query Qdrant and retrieve relevant chunks |
| **M6** | Prompt Construction | Build a prompt from retrieved context |
| **M7** | Full RAG Pipeline | Wire everything together end-to-end |

Each milestone has:
- 📖 A concept explanation
- 🧪 A standalone runnable example
- ✅ A success check

---

## Folder Structure

```
docs/phase-1-rag-foundations/
├── README.md                        ← You are here
├── milestone-1-data-ingestion/
│   ├── concept.md
│   └── example.py
├── milestone-2-chunking/
│   ├── concept.md
│   └── example.py
├── milestone-3-embeddings/
│   ├── concept.md
│   └── example.py
├── milestone-4-qdrant-setup/
│   ├── concept.md
│   └── example.py
├── milestone-5-retrieval/
│   ├── concept.md
│   └── example.py
├── milestone-6-prompt-construction/
│   ├── concept.md
│   └── example.py
└── milestone-7-full-rag-pipeline/
    ├── concept.md
    └── example.py
```

---

## Prerequisites

Install these before starting:

```bash
# Python dependencies
pip install qdrant-client sentence-transformers ollama requests

# Start Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant

# Start Ollama with Qwen3
ollama pull qwen3:8b
ollama serve
```

---

## Start Here

👉 Go to [Milestone 1 — Data Ingestion](./milestone-1-data-ingestion/concept.md)
