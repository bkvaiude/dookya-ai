# Phase 2 — Advanced Retrieval

> **Goal**: Make retrieval *accurate*, not just *working*. Phase 1 built the pipeline. Phase 2 makes it production-grade.

---

## What You Had After Phase 1 (The Problem)

```
User: "Common issues with Bullet 350"
→ cosine similarity only
→ retrieves nothing (words don't match reviews)
→ wrong answer
```

**Phase 2 fixes all of this:**
```
User: "Common issues with Bullet 350"
→ Multi-query expansion (3 query variants)
→ Metadata pre-filter (bike_name, use_case, rating)
→ Hybrid search (dense vectors + BM25 keyword)
→ Score fusion (RRF algorithm)
→ Cross-encoder reranking
→ Streaming LLM response
→ Correct answer, visible immediately
```

---

## ⚡ Before You Start

> **All milestones in Phase 2 require Qdrant + Phase 1 data already loaded.**

```bash
# 1. Start services
docker start qdrant       # Qdrant (all milestones)
ollama serve              # Ollama (M6 only — separate terminal)

# 2. Install the one new Phase 2 dependency
pipenv run pip install rank-bm25

# 3. Verify your environment
cd ~/projects/highguts/dookya-ai
pipenv run python docs/healthcheck.py

# 4. Ensure bike_reviews data exists in Qdrant (from Phase 1 M4)
curl -s http://localhost:6333/collections/bike_reviews | python3 -m json.tool
```

📖 **First-time setup:** [docs/SETUP.md](../SETUP.md)

---

## What Each Milestone Needs

| Milestone | Qdrant + bike_reviews? | Ollama? | rank-bm25? |
|---|---|---|---|
| M1 — Metadata Filtering | ✅ Yes | ❌ No | ❌ No |
| M2 — Sparse Search (BM25) | ❌ No (in-memory) | ❌ No | ✅ `pipenv run pip install rank-bm25` |
| M3 — Hybrid Search | ✅ Yes | ❌ No | ✅ Yes |
| M4 — Retrieval Evaluation | ✅ Yes | ❌ No | ✅ Yes |
| M5 — Cross-Encoder Reranking | ✅ Yes | ❌ No | ✅ Yes |
| M6 — Streaming + Multi-Query | ✅ Yes | ✅ `ollama serve` | ✅ Yes |

---

## How to Run Any Example

```bash
# Always from the project root:
cd ~/projects/highguts/dookya-ai

pipenv run python docs/phase-2-advanced-retrieval/milestone-1-metadata-filtering/example.py
pipenv run python docs/phase-2-advanced-retrieval/milestone-2-sparse-search/example.py
pipenv run python docs/phase-2-advanced-retrieval/milestone-3-hybrid-search/example.py
pipenv run python docs/phase-2-advanced-retrieval/milestone-4-retrieval-evaluation/example.py
pipenv run python docs/phase-2-advanced-retrieval/milestone-5-reranking/example.py
pipenv run python docs/phase-2-advanced-retrieval/milestone-6-streaming-multiquery/example.py
```

> ⚠️ **Important:** Run from the **project root**, not from inside the milestone folder.

---

## Learning Objectives

By the end of Phase 2, you will understand:

| Concept | What You Will Know |
|---|---|
| Metadata Filtering | Filter before you search → faster, safer, more precise |
| Sparse Search (BM25) | Keyword matching catches exact terms embeddings miss |
| Hybrid Search | Dense + sparse fusion consistently beats either alone |
| Retrieval Evaluation | Precision@K, Recall@K, F1@K, MRR — measure what works |
| Cross-Encoder Reranking | True relevance reordering before LLM sees results |
| Streaming + Multi-Query | Better UX + query expansion for improved recall |

---

## Baby Steps — 6 Milestones

| # | Milestone | Core Concept | Key Learning |
|---|---|---|---|
| **M1** | Metadata Filtering | Filter before search | `must` / `should` Qdrant filters |
| **M2** | Sparse Search (BM25) | Keyword matching | TF-IDF intuition, BM25 formula |
| **M3** | Hybrid Search | RRF fusion | Why hybrid > dense alone |
| **M4** | Retrieval Evaluation | Measure quality | Precision@K, Recall@K |
| **M5** | Cross-Encoder Reranking | True relevance | Bi-encoder vs cross-encoder |
| **M6** | Streaming + Multi-Query | Recall + UX | Token streaming, query expansion |

Each milestone has:
- 📖 `concept.md` — read this first
- 🧪 `example.py` — run this second
- ✅ Success check in the output

---

## Phase 2 Success Criteria

> **System consistently retrieves relevant review chunks.**

Measured by:
- **Precision@3 > 0.80** on a set of 10 test queries
- Hybrid beats dense-only on at least 7/10 queries
- Streaming response — first token visible within 2s

---

## Folder Structure

```
docs/phase-2-advanced-retrieval/
├── README.md                              ← You are here
├── milestone-1-metadata-filtering/
│   ├── concept.md                         ← Read first
│   └── example.py                         ← Run: pipenv run python ...
├── milestone-2-sparse-search/
│   ├── concept.md
│   └── example.py
├── milestone-3-hybrid-search/
│   ├── concept.md
│   └── example.py
├── milestone-4-retrieval-evaluation/
│   ├── concept.md
│   └── example.py
├── milestone-5-reranking/
│   ├── concept.md
│   └── example.py
└── milestone-6-streaming-multiquery/
    ├── concept.md
    └── example.py
```

---

## Start Here

👉 [Milestone 1 — Metadata Filtering](./milestone-1-metadata-filtering/concept.md)
