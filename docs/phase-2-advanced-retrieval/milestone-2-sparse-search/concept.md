# Milestone 2 — Sparse Search (BM25)

## 🎯 Goal

Understand **sparse retrieval** — keyword-based search that finds exact word matches. Learn why it complements dense embeddings and how to implement BM25.

---

## 📖 Concept

### Dense vs Sparse: Two Different Ways to Find Relevant Text

You already know dense retrieval (Phase 1 — BGE-M3 embeddings). Now meet its complement:

| Property | Dense (BGE-M3) | Sparse (BM25) |
|---|---|---|
| **How** | Semantic meaning as a vector | Term frequency statistics |
| **Strengths** | Finds synonyms, concepts | Finds exact keywords, model numbers |
| **Weaknesses** | Misses exact terms | Misses paraphrases |
| **Example win** | "oil leak" → "fluid leakage" ✅ | "RTR160 4V" → "RTR160 4V" ✅ |
| **Example fail** | "RTR160 4V" → finds generic engine text ⚠️ | "engine shakes" → misses "vibrations" ⚠️ |

**Insight**: Neither is complete alone. Together they form Hybrid Search (Milestone 3).

---

## 🔑 What is BM25?

**BM25** (Best Match 25) is the industry standard for keyword search — it's what Google, Elasticsearch, and Lucene use under the hood.

### How BM25 Scores a Document

For a query "vibration highway speed":

```
Score = Σ IDF(term) × TF_normalized(term, doc)

Where:
  IDF = log((N - df + 0.5) / (df + 0.5))
        ↑ rare words get higher weight
        (N = total docs, df = docs containing the term)

  TF_normalized = tf × (k1 + 1) / (tf + k1 × (1 - b + b × doc_len/avg_len))
                  ↑ raw term count, adjusted for doc length
                  (k1 = 1.5, b = 0.75 — standard BM25 parameters)
```

**In plain English**: Words that appear often in a document AND rarely in the collection → high score. Long documents are penalized (normalized by length).

---

## 🔑 When BM25 Wins Over Dense Embeddings

| Scenario | BM25 | Dense |
|---|---|---|
| `"RTR 310"` → find RTR 310 reviews | ✅ Exact match | ⚠️ May match other sports bikes |
| `"single-channel ABS"` specific feature | ✅ Term match | ⚠️ May broaden to "safety features" |
| `"8000km engine oil leak"` specific event | ✅ Precise | ⚠️ Diluted by oil-related chunks |
| `"bike shakes at speed"` paraphrase | ❌ No match | ✅ Semantic match for "vibrations" |

---

## 🔑 Sparse Vectors in Qdrant

Qdrant supports sparse vectors natively (v1.7+). Instead of a fixed 1024-dimension dense vector, a sparse vector stores only the **non-zero** term weights:

```python
# Dense vector (1024 floats, ALL positions filled)
[0.12, -0.34, 0.87, 0.02, ..., 0.11]  # 1024 values

# Sparse vector (only non-zero positions stored)
SparseVector(
    indices=[42, 317, 891, 1204],       # which terms fired
    values=[0.74, 0.31, 0.92, 0.18]    # their BM25 weights
)
```

This is memory-efficient — most terms are zero for any given document.

---

## 🔑 Vocabulary and Tokenization

BM25 works on **tokens** (words after cleaning):

```
"The Hunter 350 looks amazing and turns heads everywhere."
→ tokens: ["hunter", "350", "looks", "amazing", "turns", "heads", "everywhere"]
   (lowercase, stop words removed: "the", "and")
```

The **vocabulary** is built from ALL chunks in the corpus. Each unique token gets an index. Sparse vector indices correspond to vocabulary positions.

---

## ✅ Success Check

After running `example.py` you should see:
- BM25 index built from all chunks
- A query returning exact-keyword matching chunks
- BM25 top results vs Dense top results — they should differ for keyword-specific queries
- BM25 winning for model numbers / exact feature names
- Dense winning for paraphrased/semantic queries

---

## 📦 Install

```bash
pip install rank-bm25
```

---

## 🔗 Next Step

👉 [Milestone 3 — Hybrid Search](../milestone-3-hybrid-search/concept.md)
