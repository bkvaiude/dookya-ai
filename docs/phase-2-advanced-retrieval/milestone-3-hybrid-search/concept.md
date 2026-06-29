# Milestone 3 — Hybrid Search

## 🎯 Goal

Combine dense (semantic) and sparse (keyword) retrieval into one unified search system using **Reciprocal Rank Fusion (RRF)** — the industry-standard algorithm for merging ranked lists.

---

## 📖 Concept

### Why Hybrid?

| Query Type | Dense | Sparse | Hybrid |
|---|---|---|---|
| "shakes at highway speed" | ✅ | ❌ | ✅ |
| "RTR 160 4V dual ABS" | ❌ | ✅ | ✅ |
| "oil leak 8000km" | ⚠️ | ✅ | ✅ |
| "comfortable city commuter" | ✅ | ⚠️ | ✅ |

Hybrid search **always performs at least as well as the better of the two** — and often better than either alone.

---

## 🔑 Score Fusion: The Core Problem

Dense and sparse scores live on completely different scales:

```
Dense (cosine similarity): 0.0 → 1.0
BM25 score:                0.0 → 12.7  (depends on corpus size!)
```

You cannot simply add them — a BM25 score of 5.0 would always dominate a dense score of 0.85. You need a way to make them **comparable**.

---

## 🔑 Reciprocal Rank Fusion (RRF)

RRF converts scores to **ranks**, then fuses the ranks:

```
RRF(doc, k=60) = Σ  1 / (k + rank_in_list)
                 ↑ sum over ALL retrieval methods

Where k=60 is a smoothing constant (standard value)
```

**Example**:

| Chunk | Dense Rank | BM25 Rank | RRF Score |
|---|---|---|---|
| "vibrations at 80 kmph" | #1 | #3 | 1/(60+1) + 1/(60+3) = **0.0321** |
| "engine oil leak 8000km" | #4 | #1 | 1/(60+4) + 1/(60+1) = **0.0313** |
| "looks amazing" | #2 | #8 | 1/(60+2) + 1/(60+8) = **0.0307** |

**The magic**: A chunk that ranks #1 in BM25 and #4 in Dense beats a chunk that ranks #2 in Dense but #8 in BM25.

---

## 🔑 Alpha Weighting (Optional)

Some implementations add an **alpha** weight to control the balance:

```
score = alpha × dense_score + (1-alpha) × sparse_score
        (after normalizing both to 0-1 range)

alpha = 0.7  → 70% dense, 30% sparse (semantic-heavy)
alpha = 0.3  → 30% dense, 70% sparse (keyword-heavy)
alpha = 0.5  → balanced hybrid (default)
```

For our bike RAG, use `alpha = 0.6` (slightly semantic-heavy — users ask naturally).

---

## 🔑 Qdrant Native Hybrid Search (v1.10+)

Qdrant supports hybrid search natively using **named vectors**. You store both dense and sparse vectors in the same point:

```python
# Store a point with BOTH vectors
client.upsert(
    collection_name="bike_reviews_hybrid",
    points=[
        PointStruct(
            id=...,
            vector={
                "dense": [0.12, -0.34, ...],   # BGE-M3 1024-dim
                "sparse": SparseVector(indices=[42, 317], values=[0.74, 0.31])
            },
            payload={...}
        )
    ]
)

# Query with BOTH and let Qdrant fuse with RRF
client.query_points(
    collection_name="bike_reviews_hybrid",
    prefetch=[
        Prefetch(query=dense_vector,  using="dense",  limit=20),
        Prefetch(query=sparse_vector, using="sparse", limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=5,
)
```

In this milestone we implement a **Python-side RRF** (no new Qdrant collection needed) to deeply understand the algorithm. Qdrant-native comes when you're ready.

---

## ✅ Success Check

After running `example.py` you should see:
- Dense-only and BM25-only results for 3 test queries
- RRF fused ranking for the same queries
- Hybrid result ordering that makes more sense than either alone
- The "vibrations" + keyword query returning the right chunk at #1

---

## 🔗 Next Step

👉 [Milestone 4 — Retrieval Evaluation](../milestone-4-retrieval-evaluation/concept.md)
