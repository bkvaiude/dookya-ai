# Milestone 6 — Full Single Agent (BikeAgent)

## 🎯 Goal

Assemble all nodes into a single `BikeAgent` class that handles any bike query end-to-end — with full execution tracing, streaming output, and error recovery.

---

## 📖 What This Milestone Assembles

```
BikeAgent.query(user_question):
    [1] IntentNode    — classify query (M1)
    [2] PlannerNode   — build execution plan (M3)
    [3] ExecutionNode — run tools, pass results (M4)
    [4] ResponseNode  — generate streaming answer (Phase 2 M6)
    [5] TraceNode     — report full performance trace (M5)
```

Every node modifies `AgentState` and logs timing to `ExecutionTrace`.

---

## 🔑 The Complete Phase 4 Success Criteria

From the PRD:

> **Agent successfully routes requests.**

The BikeAgent must handle all 4 test queries automatically:

```
✅ "What do owners complain about Hunter 350?"
   → review_search → Qdrant filter (sentiment=negative) → streaming answer

✅ "Compare R15 V4 vs Apache RTR 310"  
   → comparison → compare_bikes() for both → structured streaming answer

✅ "Best sports bike under 2 lakh"
   → recommendation → search_products(category=sports, max_price=2.0) → ranked list answer

✅ "Compare Hunter 350 and R15, then suggest best for city"
   → multi_step → [compare + city_filter + recommend] → multi-step streaming answer
```

---

## 🔑 BikeAgent API

```python
agent = BikeAgent()

# Single query
response = agent.query("What are Hunter 350 complaints?")
print(response.answer)
print(f"Time: {response.total_ms:.0f}ms")

# With streaming (answer appears token by token)
for token in agent.stream("Compare R15 vs Apache"):
    print(token, end="", flush=True)

# Access full trace
agent.last_trace.report()
```

---

## 🔑 Phase 4 → Phase 5 Bridge

Phase 5 adds **memory** — conversation history across turns:

```python
# Phase 4 (this milestone): stateless per query
agent.query("Is Hunter 350 good for city?")
agent.query("What about highway?")   # ← agent has NO memory of previous query

# Phase 5: conversation memory
agent.chat("Is Hunter 350 good for city?")
agent.chat("What about highway?")    # ← agent remembers "Hunter 350" from previous turn
```

The `AgentState.session_id` you built in M2 is the hook for Phase 5.

---

## 🔑 Phase 4 → Phase 7 Bridge (LangGraph)

```python
# Phase 4: manual node pipeline
state = intent_node(state)
state = planner_node(state)
state = execution_node(state)
state = response_node(state)

# Phase 7: LangGraph declarative pipeline
graph = StateGraph(AgentState)
graph.add_node("intent",    intent_node)
graph.add_edge("intent",   "planner")
graph.add_node("planner",  planner_node)
graph.add_edge("planner",  "executor")
graph.add_conditional_edges("executor", should_loop, {...})
result = graph.invoke(initial_state)
```

Same code, LangGraph adds routing logic, loops, and streaming out of the box.

---

## ✅ Success Check

After running `example.py` you should see:
- All 4 test queries handled correctly without manual tool selection
- Streaming output printed token-by-token
- Full `ExecutionTrace` after each query
- Error recovery when Qdrant returns empty results
- `BikeAgent.last_trace.to_dict()` exportable for future LangSmith

---

## 🎉 Phase 4 Complete!

```
Phase 1: Question → Embed → Retrieve → Prompt → Answer
Phase 2: + Hybrid Retrieval + Reranking + Evaluation
Phase 3: + Tool Selection (LLM decides which tool)
Phase 4: + Intent Classification + Planning + State + Tracing
Phase 5: + Memory (conversation history)  ← NEXT
```
