# Milestone 2 — Agent State

## 🎯 Goal

Design `AgentState` — the typed dataclass that carries all information through an agent's execution from first intent to final answer.

---

## 📖 Concept

### Why State Matters

In Phase 3, each function received its own inputs and returned isolated outputs. There was no shared memory:

```python
# Phase 3 — isolated functions, no shared memory
tool_call = route_query(query)          # only knows: query
results   = execute_tool(tool_call)     # only knows: tool_call + args
answer    = generate_answer(results)    # only knows: results
```

In Phase 4, **state flows through every node**:

```python
# Phase 4 — state carries everything
state = AgentState(raw_query="Compare R15 vs Apache")
state = intent_node(state)         # adds: intent
state = planning_node(state)       # adds: plan
state = execution_node(state)      # adds: tool_results, timing
state = response_node(state)       # adds: final_answer
# ↑ Every node reads FROM and writes TO the same AgentState
```

This pattern is exactly how LangGraph works in Phase 7 — you're learning the mental model now.

---

## 🔑 AgentState Fields

```python
@dataclass
class AgentState:
    # Input
    raw_query      : str               # original user question
    session_id     : str               # for Phase 5 (memory)

    # After IntentNode
    intent         : Intent | None     # classified intent

    # After PlannerNode
    plan           : list[PlanStep]    # ordered execution steps

    # After ExecutionNode
    tool_results   : list[ToolResult]  # result from each executed tool
    execution_trace: list[StepRecord]  # timing of each step

    # After ResponseNode
    final_answer   : str | None        # the answer shown to user
    error          : str | None        # if something went wrong

    # Metadata
    created_at     : float             # timestamp
    total_ms       : float             # end-to-end duration
```

---

## 🔑 Immutability Pattern

Good agent state is **append-only** — nodes add to state, never delete:

```python
# Good: add to state
state.tool_results.append(new_result)
state.intent = classified_intent

# Bad: overwrite previous data
state.tool_results = []  # ← lose the history!
```

This makes debugging easy — you can inspect the full state at any point.

---

## 🔑 State as the "Paper Trail"

Think of AgentState as the agent's notebook:

```
[Page 1 — Intent]
  Query: "Compare R15 vs Apache for city"
  Intent: comparison | bikes: [R15 V4, RTR 310] | use_case: city

[Page 2 — Plan]
  Step 1: compare_bikes(R15 V4, RTR 310)
  Step 2: filter_by_use_case(city)
  Step 3: generate_comparison_answer()

[Page 3 — Results]
  Tool: compare_bikes → {R15: {...}, Apache: {...}}
  Time: 85ms

[Page 4 — Answer]
  "The Yamaha R15 V4 edges out the Apache RTR 310 for city riding..."
```

In Phase 7 (LangGraph), this notebook becomes a `TypedDict` passed between graph nodes.

---

## ✅ Success Check

After running `example.py` you should see:
- `AgentState` created and printed at each stage
- Each node mutates the state and passes it forward
- Full state printable at end — shows the complete journey
- Timing recorded in `execution_trace` at each step
- Error state demonstrated (what happens if a tool fails)

---

## 🔗 Next Step

👉 [Milestone 3 — Planning Node](../milestone-3-planning-node/concept.md)
