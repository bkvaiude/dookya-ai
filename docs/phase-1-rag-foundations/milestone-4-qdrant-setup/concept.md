# Milestone 4 — Qdrant Setup

## 🎯 Goal

Set up Qdrant vector database, create a collection, and store your first embedded chunks so they can be searched later.

---

## 📖 Concept

### What is Qdrant?

Qdrant is a **vector database** — a database specialized for storing and searching high-dimensional vectors (embeddings).

Traditional databases answer queries like:
```sql
WHERE bike_name = 'Hunter 350'
```

Qdrant answers queries like:
```
Find the 5 chunks whose vectors are most similar to my query vector
```

---

### Why Not Just Use PostgreSQL?

| Feature | PostgreSQL | Qdrant |
|---|---|---|
| Store text/JSON | ✅ | ✅ |
| Filter by field | ✅ | ✅ |
| Semantic search | ❌ | ✅ |
| Vector indexing | ❌ (slow) | ✅ (HNSW index) |
| Speed at scale | ❌ | ✅ |

In our final architecture, we use **both**:
- PostgreSQL → structured product specs, user data
- Qdrant → review embeddings, semantic search

---

### Key Qdrant Concepts

#### Collection
A **collection** is like a table in SQL — it's a named container for your vectors.

```
Collection: "bike_reviews"
├── Point 1: {id, vector, payload}
├── Point 2: {id, vector, payload}
└── Point N: {id, vector, payload}
```

#### Point
A **point** is one record in Qdrant. It has:
- `id` — unique identifier (string or integer)
- `vector` — the embedding (list of floats)
- `payload` — arbitrary JSON metadata (text, bike_name, rating, etc.)

#### HNSW Index
Qdrant uses **Hierarchical Navigable Small World (HNSW)** — a graph-based index that enables approximate nearest neighbor search in milliseconds even with millions of vectors.

You don't need to understand HNSW deeply — just know it makes search fast.

---

### Distance Metrics

When creating a collection, you specify how to measure similarity:

| Metric | Best For |
|---|---|
| **Cosine** | Text embeddings (normalized vectors) ← use this |
| **Dot Product** | When vectors are L2 normalized |
| **Euclidean** | Image embeddings, coordinate data |

We use **Cosine** with BGE-M3.

---

### Qdrant Architecture

```
Your Python App
      ↓ (HTTP / gRPC)
Qdrant Server (localhost:6333)
      ↓
Collections
      └── bike_reviews
              └── Points (id + vector + payload)
```

---

## 🚀 Start Qdrant

```bash
# Pull and start Qdrant with Docker
docker run -d \
  --name qdrant \
  -p 6333:6333 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant

# Verify it's running
curl http://localhost:6333/health
```

You can also visit: `http://localhost:6333/dashboard` — Qdrant has a built-in web UI!

---

## 📦 Install Dependency

```bash
pip install qdrant-client
```

---

## ✅ Success Check

After running `example.py` you should:
- Connect to Qdrant successfully
- Create a collection called `bike_reviews`
- Insert all chunked + embedded bike reviews
- See the collection size in Qdrant Dashboard at `http://localhost:6333/dashboard`

---

## 🔗 Next Step

👉 [Milestone 5 — Retrieval](../milestone-5-retrieval/concept.md)
