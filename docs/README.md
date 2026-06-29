# Dookya AI — Project Documentation

## Vision

AI Product Intelligence Copilot — Local-first AI that helps users make informed purchase decisions using structured product specs, owner reviews, and conversational AI.

---

## Current Status: Phase 1 — In Progress

| Phase | Topic | Status |
|---|---|---|
| **Phase 1** | RAG Foundations | ✅ Complete |
| **Phase 2** | Advanced Retrieval | ✅ Complete |
| **Phase 3** | Tool Calling | ✅ Complete |
| **Phase 4** | Agent Architecture | ✅ Complete |
| **Phase 5** | Memory | 🟡 In Progress |
| Phase 6 | MCP | ⬜ Not Started |
| Phase 7 | LangGraph | ⬜ Not Started |
| Phase 8 | Multi-Agent System | ⬜ Not Started |
| Phase 9 | Voice Assistant | ⬜ Not Started |
| Phase 10 | Product Platform | ⬜ Not Started |

---

## Project Structure

```
dookya-ai/
├── docs/                              ← Learning documentation
│   ├── README.md                      ← You are here
│   ├── phase-1-rag-foundations/       ← Phase 1 learning
│   │   ├── README.md                  ← Phase 1 overview & milestones
│   │   ├── milestone-1-data-ingestion/
│   │   ├── milestone-2-chunking/
│   │   ├── milestone-3-embeddings/
│   │   ├── milestone-4-qdrant-setup/
│   │   ├── milestone-5-retrieval/
│   │   ├── milestone-6-prompt-construction/
│   │   └── milestone-7-full-rag-pipeline/
│   └── phase-2-advanced-retrieval/    ← (coming after Phase 1)
│
└── src/                               ← Main app source code
    ├── backend/                       ← FastAPI service
    ├── frontend/                      ← React + Vite
    └── shared/                        ← Shared utilities
```

---

## Learning Philosophy

Each phase has a dedicated docs folder with:

- **`README.md`** — Phase overview, milestones, success criteria
- **`milestone-N-topic/concept.md`** — Deep conceptual explanation
- **`milestone-N-topic/example.py`** — Standalone runnable code
- Each example **only needs the previous milestone's output** — progressive learning

---

## Start Learning

👉 [Phase 1 — RAG Foundations](./phase-1-rag-foundations/README.md)

---

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | React + Vite |
| Backend | FastAPI |
| Database | PostgreSQL |
| Vector DB | Qdrant |
| LLM | Qwen3 8B (Ollama) |
| Embeddings | BGE-M3 |
| Agent Framework | LangGraph |
| MCP | FastMCP |
