# Phase 4 — Agent Architecture

> **Prerequisite**: Phase 3 complete — LLM can route and call tools automatically.

---

## Lessons Learned from Phases 1-3 (Applied Throughout)

| Phase | Lesson | Applied in Phase 4 |
|---|---|---|
| Phase 1 | `query_points()` not `search()` — deprecated | ✅ All retrieval uses `query_points()` |
| Phase 1 | `bike_name` must be in context text, not just metadata | ✅ All prompts include it in text |
| Phase 2 | Score threshold `0.4–0.7` is the sweet spot | ✅ Default `score_threshold=0.5` |
| Phase 2 | `normalize_embeddings=True` for cosine similarity | ✅ Always applied |
| Phase 3 | `format="json"` + `temperature=0` for decisions | ✅ All agent nodes use this |
| Phase 3 | Bike name normalization before Qdrant lookup | ✅ `normalize_bike()` in shared utils |
| Phase 3 | Qwen3 has `thinking` field — skip in streaming | ✅ Handled in response node |
| **NEW** | **Log execution time at EVERY step** | ✅ `StepTimer` in every milestone |

---

## Goal

Phase 3 gives us: _"1 tool call per query."_

Phase 4 gives us: _"A stateful agent that plans multiple steps, tracks what it did, recovers from errors, and routes intelligently."_

---

## What Changes in Phase 4

```
Phase 3 (1 call, 1 tool):
  User: "Compare R15 vs Apache"
  → Route → compare_bikes() → Answer

Phase 4 (multi-step agent):
  User: "Compare R15 vs Apache, then recommend which is better for city"
  → IntentAgent: {intent="compare_then_recommend", bikes=["R15","Apache"], use_case="city"}
  → PlannerAgent: steps=[compare_bikes, filter_city_use, recommend]
  → ExecutorAgent: runs each step, stores results in AgentState
  → ResponseAgent: reads full state, writes coherent final answer
```

---

## Baby Steps — 6 Milestones

| # | Milestone | Core Concept | New Skill |
|---|---|---|---|
| **M1** | Intent Classification | Classify query into intent types (not just tool names) | Structured intent schema |
| **M2** | Agent State | `AgentState` dataclass — memory within one turn | State machine thinking |
| **M3** | Planning Node | Agent writes a plan before executing | Multi-step planning |
| **M4** | Multi-Step Execution | Execute the plan step-by-step, update state | Sequential tool calls |
| **M5** | Performance Logger | Time every step — `StepTimer`, `ExecutionTrace` | Observability |
| **M6** | Full Single Agent | Wire all nodes into one `BikeAgent` class | End-to-end agent |

---

## Phase 4 Success Criteria

From the PRD:

> **Agent successfully routes requests.**

Test queries (the agent must handle all):

| Query | Expected Path |
|---|---|
| "What do owners complain about Hunter 350?" | intent→review_search → retrieve → respond |
| "Compare R15 vs Apache RTR 310" | intent→comparison → compare → respond |
| "Best sports bike under 2 lakh" | intent→recommendation → product_search → respond |
| "Is Hunter 350 good for city? And what are alternatives?" | intent→multi_step → review + recommend → respond |

---

## Performance Logging (Built Into Every Example)

Every `example.py` in Phase 4 uses a `StepTimer`:

```python
timer = StepTimer()

with timer.step("intent_classification"):
    intent = classify_intent(query)          # → logged: 1,240ms

with timer.step("tool_execution"):
    results = execute_tool(intent)           # → logged: 85ms

with timer.step("response_generation"):
    answer = generate_response(results)      # → logged: 47,320ms

timer.report()
# ┌─────────────────────────┬──────────────┬──────────┐
# │ Step                    │ Time         │ % Total  │
# ├─────────────────────────┼──────────────┼──────────┤
# │ intent_classification   │ 1,240 ms     │ 2.5%     │
# │ tool_execution          │    85 ms     │ 0.2%     │
# │ response_generation     │ 47,320 ms    │ 97.3%    │
# └─────────────────────────┴──────────────┴──────────┘
```

This builds the habit of observability before LangSmith arrives in Phase 7.

---

## Key New Concepts

- **AgentState** — typed dataclass tracking everything within one agent turn
- **Intent types** — not just tool names: `review_search`, `comparison`, `recommendation`, `multi_step`
- **Planning node** — agent writes ordered steps as JSON before executing
- **ExecutionTrace** — full log of steps, timings, inputs, outputs

---

## Folder Structure

```
docs/phase-4-agent-architecture/
├── README.md
├── shared/
│   ├── timer.py          ← StepTimer (used by ALL milestones)
│   └── constants.py      ← shared config, bike name map
├── milestone-1-intent-classification/
│   ├── concept.md
│   └── example.py
├── milestone-2-agent-state/
│   ├── concept.md
│   └── example.py
├── milestone-3-planning-node/
│   ├── concept.md
│   └── example.py
├── milestone-4-multi-step-execution/
│   ├── concept.md
│   └── example.py
├── milestone-5-performance-logger/
│   ├── concept.md
│   └── example.py
└── milestone-6-full-single-agent/
    ├── concept.md
    └── example.py
```

---

## Start Here

👉 First read `shared/timer.py` — you'll use it in every milestone.
👉 Then: [Milestone 1 — Intent Classification](./milestone-1-intent-classification/concept.md)
