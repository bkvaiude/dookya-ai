# Milestone 2 — Chunking

## 🎯 Goal

Learn how to split long review text into smaller, meaningful pieces that are optimal for embedding and retrieval.

---

## 📖 Concept

### Why Do We Need Chunking?

Reviews can be very long. If you embed an entire 500-word review as a single vector, the embedding tries to capture **all** the meaning in one number array. This leads to:

- 🔴 **Diluted meaning** — the embedding is an average of everything
- 🔴 **Imprecise retrieval** — searching for "vibrations at highway speed" might miss this review because the embedding also "contains" positive thoughts about looks

**Chunking** splits a document into smaller focused pieces so each chunk captures **one idea**.

---

## 🧠 The Chunking Problem Visualized

**Full review (1 chunk — BAD for retrieval):**
```
"The Hunter 350 looks amazing... However, vibrations above 80 kmph...
The seat becomes uncomfortable after 2 hours... Build quality is premium...
Heat shield rattles after 6 months..."
```

If you ask: _"Does Hunter 350 have vibration issues?"_
The single chunk embedding includes looks + vibrations + seat + build quality.
The vector is "average" — less precise.

---

**Same review split into chunks (GOOD for retrieval):**
```
Chunk 1: "The Hunter 350 looks amazing and turns heads everywhere."
Chunk 2: "Significant vibrations above 80 kmph on the highway."
Chunk 3: "The seat becomes uncomfortable after 2 hours of riding."
Chunk 4: "Build quality feels premium except for the heat shield rattle."
```

Now searching for "vibrations" retrieves **Chunk 2** precisely ✅

---

## 🔑 Chunking Strategies

| Strategy | How It Works | Best For |
|---|---|---|
| **Fixed-size** | Split every N characters/words | Simple, fast, predictable |
| **Sentence-based** | Split at sentence boundaries | Reviews, articles |
| **Paragraph-based** | Split at paragraph breaks | Long documents |
| **Semantic** | Group by meaning using ML | Complex docs |
| **Overlapping** | Chunks share some content at edges | Preserving context |

**For Phase 1 we use Sentence-based chunking** — perfect for reviews.

---

## 🔑 Chunk Overlap

```
Review: [S1][S2][S3][S4][S5]

Without overlap:    [S1,S2] | [S3,S4] | [S5]
With overlap (1):   [S1,S2] | [S2,S3] | [S3,S4] | [S4,S5]
```

Overlap prevents ideas that span two chunks from being lost.

---

## 🔑 What Goes in a Chunk?

Every chunk must carry:
1. **Text** — the actual content to embed
2. **Metadata** — everything needed to filter or display later:
   - `bike_name`, `bike_id`
   - `review_id`, `reviewer`
   - `chunk_index` — position in the original review
   - `use_case`, `rating`

---

## ✅ Success Check

After running `example.py` you should see:
- Each review broken into sentence-level chunks
- Each chunk retaining all metadata
- Chunk sizes printed (aim for 30–150 words per chunk)
- Total chunk count across all reviews

---

## 🔗 Next Step

👉 [Milestone 3 — Embeddings](../milestone-3-embeddings/concept.md)
