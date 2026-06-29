# Phase 3 — Tool Calling

> **Prerequisite**: Phase 2 complete — you understand hybrid retrieval, evaluation, and reranking.

---

## Goal

Phase 2 made retrieval *accurate*. Phase 3 makes the system *intelligent*.

Instead of always doing the same retrieval pipeline, the LLM now **decides which tool to use** based on what the user asked.

---

## The Problem Phase 3 Solves

In Phase 2, the pipeline was hardcoded:

```
Every query → Hybrid Retrieve → Rerank → LLM → Answer
```

But real queries need different strategies:

| User Query | What's Actually Needed |
|---|---|
| "What are complaints about Hunter 350?" | Search reviews (with complaint filter) |
| "Compare R15 vs RTR 310" | Comparison tool (two bikes, side-by-side) |
| "Best sports bike under 2 lakh" | Product search (filter by category + price) |
| "What is the engine size of Hunter 350?" | Spec lookup (structured DB, not reviews) |

A hardcoded pipeline gives the same response to all of these. A tool-calling system **routes correctly**.

---

## What You Build in Phase 3

```
User: "Compare R15 vs Apache RTR 310"
    ↓
[LLM reads the query + available tools]
    ↓
LLM decides: "I need compare_bikes(bike_a='R15 V4', bike_b='Apache RTR 310')"
    ↓
[Tool executes] → retrieves specs + reviews for BOTH bikes
    ↓
LLM generates comparison answer
```

---

## Baby Steps — 5 Milestones

| Milestone | Topic | Core Concept |
|---|---|---|
| **M1** | What is Tool Calling? | Function schemas, JSON output, LLM as decision maker |
| **M2** | Single Tool — Review Search | LLM calls `search_reviews()` with extracted parameters |
| **M3** | Multi-Tool Router | LLM picks from 3 tools based on query intent |
| **M4** | Tool Results → Answer | Use tool output as context to generate the final response |
| **M5** | Full Tool-Calling Pipeline | Intent → Route → Execute → Respond end-to-end |

---

## Phase 3 Success Criteria

From the PRD:

> **LLM chooses the correct tool automatically.**

Test set — the system must route all of these correctly:
- "What do owners complain about Hunter 350?" → `search_reviews`
- "Compare R15 vs Apache RTR 310" → `compare_bikes`
- "Best sports bike under 2 lakh" → `search_products`

---

## The 3 Tools

```python
def search_reviews(bike_name: str, use_case: str | None, sentiment: str | None) -> list[Chunk]:
    """Search owner reviews for a specific bike."""

def compare_bikes(bike_a: str, bike_b: str, aspect: str | None) -> dict:
    """Compare two bikes on specs and reviews."""

def search_products(category: str | None, max_price: int | None, use_case: str | None) -> list[Bike]:
    """Find bikes matching criteria."""
```

---

## New Concept: Structured Output

For tools to work, the LLM must output **valid JSON** — not free text:

```
❌ Bad:  "I think you should search for Hunter 350 reviews"
✅ Good: {"tool": "search_reviews", "args": {"bike_name": "Hunter 350", "use_case": null}}
```

You'll learn how to force this using Ollama's `format` parameter.

---

## Dependencies

```bash
# Everything already installed from Phase 1+2 — no new installs for M1-M4
# M5 uses the full stack: qdrant + bge-m3 + ollama
pip install ollama qdrant-client sentence-transformers rank-bm25
```

---

## Folder Structure

```
docs/phase-3-tool-calling/
├── README.md
├── milestone-1-what-is-tool-calling/
│   ├── concept.md
│   └── example.py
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
