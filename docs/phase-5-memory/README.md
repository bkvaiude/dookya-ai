# Phase 5 — Memory

> **Goal**: Transform the stateless agent into an assistant that remembers context across turns. Phase 4 answered questions. Phase 5 holds a conversation.

---

## The Problem Phase 5 Solves

```
Phase 4 (stateless):
  Turn 1: "Is Hunter 350 good for city?"    → answers correctly
  Turn 2: "What about on highway?"          → FAILS — who is "it"? What bike?
  Turn 3: "Which reviewers mentioned noise?" → FAILS — no context

Phase 5 (with memory):
  Turn 1: "Is Hunter 350 good for city?"    → answers + stores {bike: Hunter 350}
  Turn 2: "What about on highway?"          → recalls Hunter 350, answers highway
  Turn 3: "Which reviewers mentioned noise?"→ recalls past search, answers from history
```

Memory is what transforms a Q&A bot into an **assistant**.

---

## ⚡ Before You Start

> **M1-M4 need Ollama. M5-M6 also need Qdrant.**

```bash
# 1. Start services
docker start qdrant       # Qdrant (M5, M6 only)
ollama serve              # Ollama (M1, M2, M4, M6 — separate terminal)

# 2. Verify environment
cd ~/projects/highguts/dookya-ai
pipenv run python docs/healthcheck.py
```

📖 **First-time setup:** [docs/SETUP.md](../SETUP.md)

---

## What Each Milestone Needs

| Milestone | Qdrant? | Ollama? | SQLite? | New packages? |
|---|---|---|---|---|
| M1 — Conversation Buffer | ❌ No | ✅ `ollama serve` | ❌ No | ❌ No |
| M2 — Entity Extraction | ❌ No | ✅ Yes | ❌ No | ❌ No |
| M3 — Entity Memory Store | ❌ No | ❌ No | ✅ (built-in) | ❌ No |
| M4 — Memory-Augmented Prompt | ❌ No | ✅ Yes | ✅ Yes | ❌ No |
| M5 — Semantic Memory Search | ✅ Yes | ❌ No | ❌ No | ❌ No |
| M6 — Full Memory Agent | ✅ Yes | ✅ Yes | ✅ Yes | ❌ No |

> ✔ All packages already installed in pipenv. SQLite is built into Python.

---

## How to Run Any Example

```bash
# Always from the project root:
cd ~/projects/highguts/dookya-ai

pipenv run python docs/phase-5-memory/milestone-1-conversation-buffer/example.py
pipenv run python docs/phase-5-memory/milestone-2-entity-extraction/example.py
pipenv run python docs/phase-5-memory/milestone-3-entity-memory-store/example.py
pipenv run python docs/phase-5-memory/milestone-4-memory-augmented-prompt/example.py
pipenv run python docs/phase-5-memory/milestone-5-semantic-memory-search/example.py
pipenv run python docs/phase-5-memory/milestone-6-full-memory-agent/example.py
```

> ⚠️ **Important:** Run from the **project root** — `shared/timer.py` and `shared/memory_types.py` resolve relative to it.

---

## Memory Architecture (3 Tiers)

```
Tier 1 — Conversation Buffer   (short-term, per session)
  What: last N turns of the conversation (FIFO deque)
  Why : "What about highway?" needs the last question to make sense
  TTL : ends when session ends

Tier 2 — Entity Memory         (medium-term, extracted facts)
  What: {bike_name, use_case, sentiment, user_preferences} → SQLite
  Why : "compare with R15 I asked about" needs entity recall
  TTL : per session, optionally persistent

Tier 3 — Semantic Memory       (long-term, embedded past answers)
  What: past Q&A pairs embedded with BGE-M3, stored in Qdrant
  Why : "didn't we cover oil leaks earlier?" → find similar past turn
  TTL : permanent (for registered users)
```

---

## Lessons Carried Forward (All Phases)

| Source | Lesson | Applied |
|---|---|---|
| Phase 1 | `query_points()` not `search()` | ✅ Semantic memory search |
| Phase 2 | `normalize_embeddings=True` | ✅ Memory embeddings always normalized |
| Phase 3 | `format="json"` + `temperature=0` for decisions | ✅ Entity extraction |
| Phase 4 | `StepTimer` on every step | ✅ Memory read/write steps timed |
| Phase 4 | `session_id` hook | ✅ Sessions link turns together |
| Phase 4 | `normalize_bike()` before storage | ✅ Entities normalized before saving |

---

## Baby Steps — 6 Milestones

| # | Milestone | Core Concept | Key Learning |
|---|---|---|---|
| **M1** | Conversation Buffer | Sliding window of last N turns | FIFO deque, prompt injection |
| **M2** | Entity Extraction | LLM extracts bikes/preferences from each turn | JSON schema, fast-path skip |
| **M3** | Entity Memory Store | CRUD for entities in SQLite | SQLite + dataclass, survive restart |
| **M4** | Memory-Augmented Prompt | Inject buffer + entities into prompt | Context budget, WITH vs WITHOUT |
| **M5** | Semantic Memory Search | Embed past turns → Qdrant search | `conversation_memory` collection |
| **M6** | Full Memory Agent | `MemoryAgent` with `.chat()` interface | All 3 tiers wired together |

Each milestone has:
- 📖 `concept.md` — read this first
- 🧪 `example.py` — run this second
- ✅ Success check in the output

---

## Phase 5 Success Criteria

> **Agent remembers context across turns.**

5-turn test conversation (all must work without re-specifying the bike):

```
Turn 1: "Is Hunter 350 good for city?"         → answers + stores entity
Turn 2: "What about on highway?"               → recalls Hunter 350
Turn 3: "Who complained about vibrations?"     → recalls earlier mentions
Turn 4: "Compare it with R15"                  → "it" = Hunter 350 from memory
Turn 5: "What did we discuss earlier?"         → summarises conversation
```

---

## Folder Structure

```
docs/phase-5-memory/
├── README.md                              ← You are here
├── shared/
│   ├── timer.py                           ← StepTimer (from Phase 4)
│   └── memory_types.py                    ← ConversationTurn, Entity, MemoryConfig
├── milestone-1-conversation-buffer/
│   ├── concept.md                         ← Read first
│   └── example.py                         ← Run: pipenv run python ...
├── milestone-2-entity-extraction/
│   ├── concept.md
│   └── example.py
├── milestone-3-entity-memory-store/
│   ├── concept.md
│   └── example.py
├── milestone-4-memory-augmented-prompt/
│   ├── concept.md
│   └── example.py
├── milestone-5-semantic-memory-search/
│   ├── concept.md
│   └── example.py
└── milestone-6-full-memory-agent/
    ├── concept.md
    └── example.py
```

---

## Start Here

👉 [Milestone 1 — Conversation Buffer](./milestone-1-conversation-buffer/concept.md)
