# Milestone 1 — Metadata Filtering

## 🎯 Goal

Learn how to narrow the search space **before** vector similarity kicks in, so Qdrant only searches within relevant chunks.

---

## 📖 Concept

### The Problem with Phase 1 Retrieval

In Phase 1, when you asked about Hunter 350, Qdrant searched **every chunk in the database** — including R15 V4 reviews. The correct chunks won because they had higher similarity, but this wastes compute and creates confusion risk.

```
Phase 1 (no filter):
User: "vibration issues in Hunter 350"
Qdrant searches ALL 30 chunks → returns top 3
Risk: a high-scoring R15 chunk sneaks in
```

```
Phase 2 (with filter):
User: "vibration issues in Hunter 350"
Qdrant filters to ONLY Hunter 350 chunks first → then ranks by similarity
Result: always returns Hunter 350 content only ✅
```

---

## 🔑 How Qdrant Filtering Works

Qdrant supports **payload filtering** — filtering on the JSON fields you stored with each point.

```python
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

# Filter by exact field value
Filter(must=[
    FieldCondition(key="bike_name", match=MatchValue(value="Royal Enfield Hunter 350"))
])

# Filter with multiple conditions (AND)
Filter(must=[
    FieldCondition(key="bike_name", match=MatchValue(value="Royal Enfield Hunter 350")),
    FieldCondition(key="use_case", match=MatchValue(value="highway")),
])

# Filter by numeric range
Filter(must=[
    FieldCondition(key="rating", range=Range(gte=3))  # rating >= 3
])

# OR conditions
Filter(should=[
    FieldCondition(key="use_case", match=MatchValue(value="city")),
    FieldCondition(key="use_case", match=MatchValue(value="highway")),
])

# Combine: must + must_not
Filter(
    must=[FieldCondition(key="bike_name", match=MatchValue(value="Royal Enfield Hunter 350"))],
    must_not=[FieldCondition(key="rating", range=Range(gte=5))]  # exclude 5-star reviews
)
```

---

## 🔑 Filter Strategies by Query Type

| User Question | Smart Filter |
|---|---|
| "Hunter 350 problems" | `bike_name = "Royal Enfield Hunter 350"` |
| "Best city commuter bike" | `use_case = "city"` |
| "Common complaints" | `rating < 4` (low-rated reviews) |
| "Highway touring bikes" | `use_case = "highway"` |
| "Trusted reviews only" | `ownership_months >= 6` |
| "Sports bike comparison" | `bike_category = "sports"` |

---

## 🔑 Pre-filter vs Post-filter

| Type | When | How |
|---|---|---|
| **Pre-filter** | Filter BEFORE vector search (Qdrant does this) | `query_filter=` in `query_points()` |
| **Post-filter** | Filter AFTER retrieval in Python | `[r for r in results if r.payload["rating"] >= 3]` |

**Always prefer pre-filtering** — it's faster because Qdrant doesn't even look at excluded points.

---

## 🔑 The `query_points()` API (Phase 1 Fix Applied)

```python
# ✅ Correct (qdrant-client >= 1.10)
results = client.query_points(
    collection_name="bike_reviews",
    query=query_vector,           # your embedding as a list
    query_filter=my_filter,       # optional metadata filter
    limit=5,
    score_threshold=0.5,
    with_payload=True,
)
# Results are in results.points (not results directly)
chunks = results.points
```

---

## ✅ Success Check

After running `example.py` you should see:
- Unfiltered query returns chunks from multiple bikes
- `bike_name` filtered query returns **only** Hunter 350 chunks
- `use_case` + `bike_name` double-filter returns only highway Hunter 350 chunks
- `rating` range filter returns only low-rated (complaint) chunks
- No incorrect bike chunks appear in filtered results

---

## 🔗 Next Step

👉 [Milestone 2 — Sparse Search](../milestone-2-sparse-search/concept.md)
