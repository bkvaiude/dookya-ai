# Milestone 5 — Semantic Memory Search

## 🎯 Goal

Embed each conversation turn with BGE-M3 and store it in Qdrant. When a new query arrives, search for **semantically similar past turns** — even if they're no longer in the buffer window.

---

## 📖 Concept

### When the Buffer Isn't Enough

The buffer only holds the last N turns. But conversations can be long:

```
Turn 1:  "Hunter 350 vibrates above 80 kmph" (Ravi Kumar mentioned this)
...
Turn 18: "Who mentioned the vibration issue?"

Buffer only has turns 14-18 → Turn 1 is gone!
Semantic search finds Turn 1 by similarity → recalled correctly.
```

---

## 🔑 The Semantic Memory Pipeline

```
After each turn:
  1. Embed the turn content with BGE-M3
  2. Store (embedding + turn_id + role + content) in Qdrant
     collection: "conversation_memory"

On new query:
  1. Embed the query
  2. Search "conversation_memory" with session_id filter
  3. Return top-K similar past turns (score ≥ 0.6)
  4. Add to MemorySnapshot.semantic_matches
```

---

## 🔑 Qdrant Collection for Memory

```python
# Different collection from bike_reviews!
MEMORY_COLLECTION = "conversation_memory"

# Payload per point
{
    "turn_id"   : "t001",
    "session_id": "abc123",
    "role"      : "user",
    "content"   : "Is Hunter 350 good for city?",
    "timestamp" : 1719000000.0,
}
```

Filter by `session_id` so users never see each other's memories.

---

## 🔑 Lessons Applied — Phase 1/2 in Memory Context

| Lesson | Applied |
|---|---|
| `query_points()` not `search()` | ✅ always |
| `normalize_embeddings=True` | ✅ BGE-M3 encoding |
| `score_threshold=0.6` | ✅ higher than RAG (0.5) — memories must be very similar |
| `bike_name in query text` | N/A — queries are natural language, not bike names |
| Session filter via Qdrant `must` | ✅ user isolation |

---

## 🔑 When Semantic Memory Fires vs Stays Silent

```
Query: "What about on highway?"         → NO semantic hit needed (buffer has it)
Query: "Who mentioned vibrations?"      → FINDS Turn 1 (semantically similar)
Query: "What did Ravi Kumar say?"       → FINDS reviewer mention from many turns ago
Query: "Compare with what you told me" → FINDS most similar assistant turn
```

Threshold 0.6 is intentionally high — only inject when highly confident it's relevant.

---

## ✅ Success Check

After running `example.py` you should see:
- Turns embedded and stored in Qdrant `conversation_memory` collection
- "Who mentioned vibrations?" correctly retrieves Turn 1 via semantic search
- Session filter verified — searches only find turns from the right session
- `StepTimer` logging embed time + Qdrant upsert + query separately

---

## 🔗 Next Step

👉 [Milestone 6 — Full Memory Agent](../milestone-6-full-memory-agent/concept.md)
