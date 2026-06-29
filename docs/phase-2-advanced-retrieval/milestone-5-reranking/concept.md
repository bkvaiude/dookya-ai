# Milestone 5 — Cross-Encoder Reranking

## 🎯 Goal

Use a **cross-encoder** model to re-score retrieved chunks by their true relevance to the query — producing a better final ordering before sending to the LLM.

---

## 📖 Concept

### The Two-Stage Retrieval Pattern

```
Stage 1 — Candidate Retrieval (fast, approximate):
    Hybrid Search → Top-20 candidates in ~100ms
               ↓
Stage 2 — Reranking (slow, precise):
    Cross-Encoder → Re-score all 20 → Top-5 → LLM
```

This pattern is used in production RAG by Cohere, Google, and most serious AI search systems.

---

## 🔑 Bi-encoder vs Cross-encoder

| Property | Bi-encoder (BGE-M3) | Cross-encoder (reranker) |
|---|---|---|
| **How** | Encodes query and doc **separately** | Processes query+doc **jointly** |
| **Speed** | Very fast — precompute doc embeddings | Slow — must process each pair |
| **Accuracy** | Good | Excellent |
| **Scale** | Can index millions of docs | Only feasible for ~20-50 docs |
| **Use case** | Stage 1: candidate retrieval | Stage 2: reranking final candidates |

**Key insight**: Because the cross-encoder sees the query AND the document together, it can understand subtle interactions (like negation: "does NOT have ABS" vs "has ABS") that a bi-encoder misses.

---

## 🔑 How a Cross-encoder Works

```
Input:  [CLS] query [SEP] document [SEP]
Output: relevance score (0.0 → 1.0)

Example:
  Query:    "Hunter 350 vibration problems"
  Doc 1:    "Vibrations above 80 kmph on the highway" → score: 0.95 ✅
  Doc 2:    "The Hunter 350 looks amazing"             → score: 0.12 ❌
  Doc 3:    "Engine struggles at 90-100 kmph"          → score: 0.78 ✅
```

---

## 🔑 Which Reranker to Use?

We use `cross-encoder/ms-marco-MiniLM-L-6-v2` — fast, good quality, runs on CPU/GPU:

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Score all candidate (query, doc) pairs
scores = reranker.predict([
    (query, doc1_text),
    (query, doc2_text),
    (query, doc3_text),
])
# Returns raw logit scores (can be negative) — sort descending
```

Other options:
- `BAAI/bge-reranker-base` — multilingual, good for Hindi later
- `mixedbread-ai/mxbai-rerank-base-v1` — newer, strong accuracy

---

## 🔑 The Full Reranking Pipeline

```python
# Step 1: Retrieve 20 candidates (fast)
candidates = hybrid_retrieve(query, top_k=20)

# Step 2: Rerank (slow but precise)
pairs = [(query, chunk.text) for chunk in candidates]
scores = reranker.predict(pairs)

# Step 3: Sort by reranker score
reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

# Step 4: Take top-5 for LLM context
final_chunks = [chunk for chunk, _ in reranked[:5]]
```

---

## 🔑 Latency Budget

| Stage | Time |
|---|---|
| Embedding (BGE-M3) | ~30ms GPU |
| Qdrant retrieval (top-20) | ~80ms |
| Cross-encoder reranking (20 pairs) | ~200ms GPU / ~800ms CPU |
| LLM generation | variable |

Total with reranking: +200-800ms. Worth it for better answers.

---

## ✅ Success Check

After running `example.py` you should see:
- Hybrid retrieval returns 10 candidates
- Cross-encoder reranker produces new scores for each
- Top-3 after reranking is different (and better) than top-3 before reranking
- A clear case where reranking moves the most relevant chunk from #4 to #1

---

## 📦 Model Download

```bash
# Models auto-download from HuggingFace on first run (~80MB)
# Already cached if you used sentence-transformers before
```

---

## 🔗 Next Step

👉 [Milestone 6 — Streaming + Multi-Query](../milestone-6-streaming-multiquery/concept.md)
