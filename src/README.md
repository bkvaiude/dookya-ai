# src — Main App Source Code

> ⚠️ This directory contains the **production application code**.  
> It is kept separate from the learning docs and examples.

## Structure (will be populated after Phase 1)

```
src/
├── backend/           ← FastAPI service
│   ├── api/           ← Route handlers
│   ├── rag/           ← RAG pipeline
│   ├── agents/        ← LangGraph agents
│   ├── memory/        ← Session + long-term memory
│   ├── mcp/           ← MCP server tools
│   └── db/            ← PostgreSQL models
│
├── frontend/          ← React + Vite app
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── hooks/
│   └── public/
│
└── shared/            ← Shared types and utilities
    └── schemas/       ← Pydantic/TypeScript schemas
```

## Development Philosophy

- Learn → Understand → Implement in `src/`
- Each component here is the "production" version of what you learned in `docs/`
- Code is clean, tested, and production-ready

## When Does This Get Built?

- **Phase 1 complete** → `src/backend/rag/` is the first real component
- **Phase 3 complete** → `src/backend/agents/` added
- **Phase 5 complete** → `src/backend/memory/` added
- **Phase 6 complete** → `src/backend/mcp/` added
- **Phase 7 complete** → Full LangGraph workflow wired
