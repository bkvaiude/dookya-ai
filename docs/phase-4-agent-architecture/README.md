# Phase 4 — Agent Architecture

> **Goal**: Build a stateful, multi-step agent. Phase 3 gave us 1 tool call. Phase 4 gives us a full agent that plans, executes multiple steps, tracks state, and logs every millisecond.

---

## What Changes in Phase 4

```
Phase 3 (1 call, 1 tool):
  User: "Compare R15 vs Apache"
  → Route → compare_bikes() → Answer

Phase 4 (multi-step agent):
  User: "Compare R15 vs Apache, then recommend which is better for city"
  → IntentAgent:   {intent="compare_then_recommend", bikes=["R15","Apache"], use_case="city"}
  → PlannerAgent:  steps=[compare_bikes, filter_city_use, recommend]
  → ExecutorAgent: runs each step, stores results in AgentState
  → ResponseAgent: reads full state, writes coherent final answer
  → ExecutionTrace: every step logged with timing
```

---

## ⚡ Before You Start

> **All milestones need Ollama. M4, M6 also need Qdrant.**

```bash
# 1. Start services
docker start qdrant       # Qdrant (M4, M6 only)
ollama serve              # Ollama (all milestones — separate terminal)

# 2. Verify environment
cd ~/projects/highguts/dookya-ai
pipenv run python docs/healthcheck.py
```

📖 **First-time setup:** [docs/SETUP.md](../SETUP.md)

---

## What Each Milestone Needs

| Milestone | Qdrant + data? | Ollama? | New packages? |
|---|---|---|---|
| M1 — Intent Classification | ❌ No | ✅ `ollama serve` | ❌ No |
| M2 — Agent State | ❌ No | ✅ Yes | ❌ No |
| M3 — Planning Node | ❌ No | ✅ Yes | ❌ No |
| M4 — Multi-Step Execution | ✅ Yes | ✅ Yes | ❌ No |
| M5 — Performance Logger | ❌ No (simulated) | ❌ No | ❌ No |
| M6 — Full Single Agent | ✅ Yes | ✅ Yes | ❌ No |

> ✔ All packages already installed in pipenv.

---

## How to Run Any Example

```bash
# Always from the project root:
cd ~/projects/highguts/dookya-ai

pipenv run python docs/phase-4-agent-architecture/milestone-1-intent-classification/example.py
pipenv run python docs/phase-4-agent-architecture/milestone-2-agent-state/example.py
pipenv run python docs/phase-4-agent-architecture/milestone-3-planning-node/example.py
pipenv run python docs/phase-4-agent-architecture/milestone-4-multi-step-execution/example.py
pipenv run python docs/phase-4-agent-architecture/milestone-5-performance-logger/example.py
pipenv run python docs/phase-4-agent-architecture/milestone-6-full-single-agent/example.py
```

> ⚠️ **Important:** Run from the **project root** — `shared/timer.py` and `shared/constants.py` are resolved relative to it.

---

## Learning Objectives

By the end of Phase 4, you will understand:

| Concept | What You Will Know |
|---|---|
| Intent Classification | Rich intent objects vs simple tool names |
| Agent State | Typed dataclass carrying all info through an agent turn |
| Planning Node | Agent writes a JSON plan before executing |
| Multi-Step Execution | Sequential tool calls with state passing |
| StepTimer / ExecutionTrace | Observability before LangSmith (Phase 7) |
| Full Agent | Intent → Plan → Execute → Respond, all in one class |

---

## Baby Steps — 6 Milestones

| # | Milestone | Core Concept | Key Learning |
|---|---|---|---|
| **M1** | Intent Classification | Detect query type + confidence | `format="json"` + `temperature=0` |
| **M2** | Agent State | `AgentState` dataclass | State machine thinking |
| **M3** | Planning Node | Write plan before executing | Fast-path vs LLM-planned |
| **M4** | Multi-Step Execution | Run plan step-by-step | `query_points()`, retry logic |
| **M5** | Performance Logger | `StepTimer` + `ExecutionTrace` | Observability pattern |
| **M6** | Full Single Agent | Wire all nodes → `BikeAgent` | End-to-end agent |

Each milestone has:
- 📖 `concept.md` — read this first
- 🧪 `example.py` — run this second
- ✅ Success check + timing table in the output

---

## Performance Logging (Built Into Every Example)

Every `example.py` uses `StepTimer` — no exceptions:

```python
from shared.timer import StepTimer

timer = StepTimer("my_pipeline")

with timer.step("intent_classification", model="qwen3:8b"):
    intent = classify_intent(query)       # → logged: 1,240ms

with timer.step("qdrant_retrieve"):
    results = client.query_points(...)    # → logged: 85ms

with timer.step("llm_answer"):
    answer = generate_response(results)   # → logged: 47,320ms

timer.report()
# ┌─────────────────────────┬──────────────┬──────────┐
# │ intent_classification   │ 1,240 ms     │  2.5%    │
# │ qdrant_retrieve         │    85 ms     │  0.2%    │
# │ llm_answer              │ 47,320 ms    │ 97.3%    │
# └─────────────────────────┴──────────────┴──────────┘
# 🐢 Bottleneck: 'llm_answer' (47,320ms)
```

---

## Phase 4 Success Criteria

> **Agent successfully routes requests.**

| Query | Expected Path |
|---|---|
| "What do owners complain about Hunter 350?" | intent→review_search → retrieve → respond |
| "Compare R15 vs Apache RTR 310" | intent→comparison → compare → respond |
| "Best sports bike under 2 lakh" | intent→recommendation → search → respond |
| "Compare R15 vs Apache, best for city?" | intent→multi_step → compare + recommend → respond |

---

## Folder Structure

```
docs/phase-4-agent-architecture/
├── README.md                              ← You are here
├── shared/
│   ├── timer.py                           ← Read this first! Used by ALL milestones
│   └── constants.py                       ← Shared config, bike name map
├── milestone-1-intent-classification/
│   ├── concept.md                         ← Read first
│   └── example.py                         ← Run: pipenv run python ...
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

👉 First read [`shared/timer.py`](./shared/timer.py) — you'll use `StepTimer` in every milestone.  
👉 Then: [Milestone 1 — Intent Classification](./milestone-1-intent-classification/concept.md)
