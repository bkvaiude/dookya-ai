# Phase 2 — Advanced Retrieval

> **Prerequisite**: Phase 1 complete — Qdrant running with `bike_reviews` collection populated.

---

## Goal

Phase 1 gave you a **working** RAG pipeline. Phase 2 makes it **accurate**.

The core problem we solve: _Phase 1 retrieval is naive. It works when the user's words exactly match the review words. But users ask questions in their own language — and good retrieval must bridge that gap._

---

## What You Had After Phase 1

```
User: "What do owners complain about Hunter 350?"
→ Retrieve top-3 chunks by cosine similarity
→ Send to LLM
→ Answer
```

**Problems with this:**
- If user asks "common issues with Bullet 350" → retrieves nothing (different words)
- If user asks about "city riding" → also retrieves highway reviews (no filter)
- No way to know if our retrieval is good or bad (no evaluation)
- Slow generation → no streaming progress feedback

---

## What You Build in Phase 2

```
User: "Common issues with Bullet 350"
→ Multi-query expansion (generate 3 query variants)
→ Hybrid Search (dense vectors + BM25 keyword matching)
→ Metadata pre-filter (bike_name, use_case, min_rating)
→ Score fusion (RRF algorithm)
→ Cross-encoder reranking (true relevance reordering)
→ Streaming LLM response
→ Better answer, faster visible output
```

---

## Baby Steps — 6 Milestones

| Milestone | Topic | Concept | Dependency |
|---|---|---|---|
| **M1** | Metadata Filtering | Filter before you search | Phase 1 Qdrant |
| **M2** | Sparse Search (BM25) | Keyword matching | `rank_bm25` |
| **M3** | Hybrid Search | Dense + Sparse fusion | M2 + Qdrant |
| **M4** | Retrieval Evaluation | Measure if you're retrieving well | Phase 1 pipeline |
| **M5** | Cross-Encoder Reranking | Reorder by true relevance | `sentence-transformers` |
| **M6** | Streaming + Multi-Query | Better UX + recall | `ollama` stream mode |

---

## Phase 2 Success Criteria

From the PRD:

> **System consistently retrieves relevant review chunks.**

Measured by:
- **Precision@K** — of the K chunks returned, how many are actually relevant?
- **Recall@K** — of all relevant chunks in the DB, how many did we find?
- Target: `Precision@3 > 0.80` on a set of 10 test queries

---

## Folder Structure

```
docs/phase-2-advanced-retrieval/
├── README.md                           ← You are here
├── milestone-1-metadata-filtering/
│   ├── concept.md
│   └── example.py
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

## New Dependencies

```bash
# Sparse search (BM25)
pip install rank-bm25

# Reranking cross-encoder
# (Already installed via sentence-transformers)

# Qdrant sparse vector support (already in qdrant-client 1.18.0)
# No new install needed
```

---

## Start Here

👉 [Milestone 1 — Metadata Filtering](./milestone-1-metadata-filtering/concept.md)
