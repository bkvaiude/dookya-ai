# Milestone 3 — Embeddings

## 🎯 Goal

Understand what embeddings are, how they capture semantic meaning, and how to generate them using the BGE-M3 model.

---

## 📖 Concept

### What is an Embedding?

An **embedding** is a mathematical representation of text as a list of numbers (a vector).

```
"vibrations at highway speed"  →  [0.12, -0.34, 0.87, 0.02, ...]
                                    (1024 numbers for BGE-M3)
```

The key insight: **similar meaning = similar numbers**

```
"vibrations at highway speed"   →  [0.12, -0.34, 0.87, ...]
"engine shakes on motorway"     →  [0.11, -0.31, 0.84, ...]  ← similar!

"great fuel economy"            →  [-0.45, 0.62, -0.21, ...]  ← very different
```

This is what makes semantic search possible — you can find relevant content even when the user uses different words.

---

## 🧠 How Similarity is Measured

We measure how similar two vectors are using **cosine similarity**:

```
similarity = cos(angle between vector A and vector B)

Range: -1.0 (opposite) to 1.0 (identical)
```

In practice:
- `> 0.85` = very similar / highly relevant
- `0.70 - 0.85` = somewhat relevant
- `< 0.50` = not related

---

## 🔑 Why BGE-M3?

BGE-M3 (BAAI General Embedding - Multi-lingual, Multi-functional, Multi-granularity) is our choice because:

| Feature | BGE-M3 | Why It Matters |
|---|---|---|
| Multilingual | 100+ languages | Future Hindi support |
| Hybrid | Dense + Sparse vectors | Better retrieval (Phase 2) |
| Long context | 8192 tokens | Can embed long reviews |
| Local | Runs on CPU/GPU | No API cost |
| Quality | SOTA benchmarks | Better answers |

---

## 🔑 Dense vs Sparse Embeddings

BGE-M3 can produce **two types** of embeddings:

| Type | How It Works | Best For |
|---|---|---|
| **Dense** | Fixed 1024-dim vector | Semantic similarity |
| **Sparse** | Variable length, keyword weights | Exact keyword matching |

In Phase 1 we use **Dense** only.
In Phase 2 we use **both** (Hybrid Search).

---

## 🔑 The Embedding Pipeline

```
Review Chunk
     ↓
[BGE-M3 Model]
     ↓
Dense Vector (1024 floats)
     ↓
Store in Qdrant (Milestone 4)
```

---

## ⚠️ Important: Embedding Consistency

> 🔴 **Critical Rule**: The **same model** must embed **both** the document chunks AND the search queries.

If chunks are embedded with BGE-M3, queries must also be embedded with BGE-M3.
Mixing models will produce garbage results.

---

## ✅ Success Check

After running `example.py` you should see:
- BGE-M3 model loaded successfully
- A chunk converted to a 1024-dimensional vector
- Two semantically similar sentences scoring `> 0.80` similarity
- Two semantically different sentences scoring `< 0.40` similarity

---

## 📦 Install Dependency

```bash
pip install sentence-transformers
```

---

## 🔗 Next Step

👉 [Milestone 4 — Qdrant Setup](../milestone-4-qdrant-setup/concept.md)
