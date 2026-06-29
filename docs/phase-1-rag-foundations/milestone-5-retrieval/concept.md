# Milestone 5 — Retrieval

## 🎯 Goal

Query Qdrant to retrieve the most relevant review chunks for a user's question, and understand how retrieval quality affects the final answer.

---

## 📖 Concept

### How Retrieval Works

```
User Question
     ↓
[Embed the question with BGE-M3]
     ↓
Query Vector (1024 floats)
     ↓
[Qdrant: find N most similar vectors]
     ↓
Top-K Chunks (ranked by similarity score)
     ↓
Pass to LLM (Milestone 6)
```

The key: **the question is embedded the same way as the documents**.
Qdrant then finds document vectors that are geometrically close to the query vector.

---

## 🔑 Top-K Retrieval

You specify how many results you want: `top_k=5` returns the 5 most similar chunks.

**How to choose K?**
- Too small (K=1): May miss relevant context
- Too large (K=20): LLM gets overwhelmed, may confuse unrelated chunks
- **Sweet spot**: K=3 to K=7 for most RAG applications

---

## 🔑 Score Threshold

You can filter out low-quality results by setting a minimum similarity score:

```python
score_threshold=0.6  # Only return chunks with similarity > 0.6
```

This prevents the LLM from receiving irrelevant context.

---

## 🔑 Metadata Filtering

Qdrant lets you filter by payload fields **before** vector search:

```python
# Only search Hunter 350 reviews
filter = Filter(must=[FieldCondition(key="bike_name", match=MatchValue(value="Royal Enfield Hunter 350"))])
```

This is called **pre-filtering** and is critical for:
- Asking about a specific bike
- Filtering by use case (city vs highway)
- Filtering by rating (only look at low-rated reviews for complaints)

---

## 🔑 Understanding the Results Object

When you query Qdrant, each result has:

```python
result.id       # Point ID
result.score    # Cosine similarity (0.0 to 1.0)
result.payload  # The metadata you stored (text, bike_name, etc.)
```

---

## 🔑 Retrieval Quality Check

After retrieval, always ask:

1. **Relevance**: Does the top result actually answer the question?
2. **Coverage**: Do the results cover different aspects of the question?
3. **No hallucination risk**: Did we retrieve wrong-bike chunks?

---

## ✅ Success Check

After running `example.py` you should see:
- Top 3 chunks retrieved for a Hunter 350 complaint query
- All retrieved chunks scoring `> 0.70`
- Filtered retrieval (only highway reviews) working correctly
- The retrieved text would clearly help an LLM answer the question

---

## 🔗 Next Step

👉 [Milestone 6 — Prompt Construction](../milestone-6-prompt-construction/concept.md)
