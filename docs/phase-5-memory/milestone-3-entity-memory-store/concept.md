# Milestone 3 — Entity Memory Store (SQLite)

## 🎯 Goal

Persist entities to **SQLite** so memory survives agent restarts. Learn CRUD operations on a lightweight embedded database — no server required.

---

## 📖 Concept

### Why SQLite?

In-memory dict (M2) is lost when the process exits. SQLite gives you:

```
Run 1:  User mentions Hunter 350 + budget 1.5L  → stored in SQLite
[agent restarts]
Run 2:  User asks "suggest something for me"    → agent reads SQLite, recalls entities!
```

SQLite is perfect here because:
- **Zero setup** — built into Python (`import sqlite3`)
- **File-based** — one `.db` file per user/session
- **ACID** — no data corruption on crash
- **Small** — entire conversation history for 100 sessions < 1MB

In production (Phase 9) you'd upgrade to PostgreSQL. Same schema, different driver.

---

## 🔑 Schema

```sql
-- Conversation turns (buffer persistence)
CREATE TABLE turns (
    turn_id     TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    timestamp   REAL NOT NULL,
    intent_type TEXT,
    tool_used   TEXT,
    duration_ms REAL DEFAULT 0
);

-- Extracted entities
CREATE TABLE entities (
    entity_id   TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    type        TEXT NOT NULL,       -- bike | use_case | sentiment | preference | constraint
    value       TEXT NOT NULL,
    source_turn TEXT,
    confidence  REAL DEFAULT 1.0,
    timestamp   REAL NOT NULL
);

-- Indexes for fast session lookups
CREATE INDEX idx_turns_session    ON turns    (session_id, timestamp);
CREATE INDEX idx_entities_session ON entities (session_id, type);
```

---

## 🔑 MemoryStore CRUD

```python
store = MemoryStore(db_path="memory.db")

# Write
store.save_turn(turn)
store.save_entities(entities)

# Read
turns    = store.get_turns(session_id, limit=10)
entities = store.get_entities(session_id)
bike     = store.get_active_bike(session_id)

# Cross-session
all_sessions = store.list_sessions()
store.delete_session(session_id)  # GDPR compliance
```

---

## 🔑 `:memory:` vs File DB

```python
MemoryStore(db_path=":memory:")   # Phase 5 testing — fast, in-process
MemoryStore(db_path="memory.db")  # Production — file-based, persistent
```

Both use the same API — switching is just changing the path string.

---

## ✅ Success Check

After running `example.py` you should see:
- Turns and entities written to SQLite
- Agent process simulated restart — fresh Python objects, same `.db` file
- Entities correctly recovered from SQLite after restart
- `get_active_bike()` returns the last bike from the recovered session
- Timing: SQLite read/write < 5ms (much faster than LLM)

---

## 🔗 Next Step

👉 [Milestone 4 — Memory-Augmented Prompt](../milestone-4-memory-augmented-prompt/concept.md)
