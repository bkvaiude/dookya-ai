# Phase 3 — Tool Calling

> **Goal**: Make the system *intelligent*. Instead of always running the same pipeline, the LLM now decides which tool to use based on what the user asked.

---

## The Problem Phase 3 Solves

Phase 2 pipeline was hardcoded — every query got the same treatment:
```
Every query → Hybrid Retrieve → Rerank → LLM → Answer
```

Real queries need different strategies:

| User Query | What's Actually Needed |
|---|---|
| "What are complaints about Hunter 350?" | Search reviews (with complaint filter) |
| "Compare R15 vs RTR 310" | Comparison tool (two bikes, side-by-side) |
| "Best sports bike under 2 lakh" | Product search (filter by category + price) |
| "Engine size of Hunter 350?" | Spec lookup (structured DB, not reviews) |

Phase 3 fixes this: **LLM routes to the right tool automatically.**

---

## ⚡ Before You Start

```bash
# 1. Start services
docker start qdrant       # Qdrant (M2, M5 only)
ollama serve              # Ollama (all milestones — separate terminal)

# 2. Verify your environment
cd ~/projects/highguts/dookya-ai
pipenv run python docs/healthcheck.py

# 3. Ensure bike_reviews data exists (from Phase 1 M4)
curl -s http://localhost:6333/collections/bike_reviews | python3 -m json.tool
```

📖 **First-time setup:** [docs/SETUP.md](../SETUP.md)

---

## What Each Milestone Needs

| Milestone | Qdrant + data? | Ollama? | New packages? |
|---|---|---|---|
| M1 — What is Tool Calling? | ❌ No | ✅ `ollama serve` | ❌ No |
| M2 — Single Tool: Review Search | ✅ Yes | ✅ Yes | ❌ No |
| M3 — Multi-Tool Router | ❌ No | ✅ Yes | ❌ No |
| M4 — Tool Results → Answer | ❌ No | ✅ Yes | ❌ No |
| M5 — Full Tool Pipeline | ✅ Yes | ✅ Yes | ❌ No |

> ✔ All packages (ollama, qdrant-client, sentence-transformers, rank-bm25) already installed in pipenv.

---

## How to Run Any Example

```bash
# Always from the project root:
cd ~/projects/highguts/dookya-ai

pipenv run python docs/phase-3-tool-calling/milestone-1-what-is-tool-calling/example.py
pipenv run python docs/phase-3-tool-calling/milestone-2-single-tool-review-search/example.py
pipenv run python docs/phase-3-tool-calling/milestone-3-multi-tool-router/example.py
pipenv run python docs/phase-3-tool-calling/milestone-4-tool-results-to-answer/example.py
pipenv run python docs/phase-3-tool-calling/milestone-5-full-tool-pipeline/example.py
```

> ⚠️ **Important:** Run from the **project root**, not from inside the milestone folder.

---

## Learning Objectives

By the end of Phase 3, you will understand:

| Concept | What You Will Know |
|---|---|
| Tool Schemas | How to define a function as a JSON schema the LLM reads |
| Structured Output | Force LLM to return valid JSON using `format="json"` + `temperature=0` |
| Tool Routing | How the LLM picks the right tool from 3+ options |
| Two-Call Pattern | Call 1: route + extract args. Call 2: generate answer from results |
| Fallback Handling | What to do when LLM picks wrong tool or outputs invalid JSON |

---

## Baby Steps — 5 Milestones

| # | Milestone | Core Concept | Key Learning |
|---|---|---|---|
| **M1** | What is Tool Calling? | Function schemas, JSON output | `format="json"`, `temperature=0` |
| **M2** | Single Tool: Review Search | LLM calls `search_reviews()` | Parameter extraction from query |
| **M3** | Multi-Tool Router | LLM picks from 3 tools | Routing accuracy measurement |
| **M4** | Tool Results → Answer | Observation → response | Each tool needs its own answer prompt |
| **M5** | Full Tool Pipeline | End-to-end | Route → Execute → Respond |

Each milestone has:
- 📖 `concept.md` — read this first
- 🧪 `example.py` — run this second
- ✅ Success check in the output

---

## The 3 Tools You Build

```python
def search_reviews(bike_name: str, use_case: str | None, sentiment: str | None) -> list[Chunk]:
    """Search owner reviews for a specific bike."""

def compare_bikes(bike_a: str, bike_b: str, aspect: str | None) -> dict:
    """Compare two bikes on specs and reviews."""

def search_products(category: str | None, max_price: int | None, use_case: str | None) -> list[Bike]:
    """Find bikes matching criteria."""
```

---

## Phase 3 Success Criteria

> **LLM chooses the correct tool automatically.**

The system must route all 3 correctly:
- `"What do owners complain about Hunter 350?"` → `search_reviews`
- `"Compare R15 vs Apache RTR 310"` → `compare_bikes`
- `"Best sports bike under 2 lakh"` → `search_products`

---

## Folder Structure

```
docs/phase-3-tool-calling/
├── README.md                              ← You are here
├── milestone-1-what-is-tool-calling/
│   ├── concept.md                         ← Read first
│   └── example.py                         ← Run: pipenv run python ...
├── milestone-2-single-tool-review-search/
│   ├── concept.md
│   └── example.py
├── milestone-3-multi-tool-router/
│   ├── concept.md
│   └── example.py
├── milestone-4-tool-results-to-answer/
│   ├── concept.md
│   └── example.py
└── milestone-5-full-tool-pipeline/
    ├── concept.md
    └── example.py
```

---

## Start Here

👉 [Milestone 1 — What is Tool Calling?](./milestone-1-what-is-tool-calling/concept.md)
