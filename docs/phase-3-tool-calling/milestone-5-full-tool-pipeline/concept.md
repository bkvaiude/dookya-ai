# Milestone 5 — Full Tool-Calling Pipeline

## 🎯 Goal

Wire everything together: query → route → execute → answer. This is the complete Phase 3 deliverable — the LLM automatically selects and runs the right tool for any bike question.

---

## 📖 Concept

### The Complete Flow

```
User: "Compare R15 V4 vs Apache RTR 310"
         ↓
[1. Router] ← Call 1 (M1-M3)
  → {"tool": "compare_bikes", "args": {"bike_a": "R15 V4", "bike_b": "Apache RTR 310"}}
         ↓
[2. Dispatcher] ← Python (M2)
  → Calls compare_bikes("Yamaha R15 V4", "TVS Apache RTR 310")
         ↓
[3. Tool Execution] ← Qdrant + DB (M2-M4)
  → Returns structured comparison dict
         ↓
[4. Answer Generator] ← Call 2 (M4)
  → "The R15 V4 offers..."
         ↓
User sees the final answer + streaming
```

---

## 🔑 The Dispatcher Pattern

The **dispatcher** maps tool names to actual Python functions:

```python
TOOL_REGISTRY = {
    "search_reviews" : search_reviews,
    "compare_bikes"  : compare_bikes,
    "search_products": search_products,
}

def dispatch(tool_name: str, args: dict) -> dict:
    """Execute the selected tool with the extracted arguments."""
    tool_fn = TOOL_REGISTRY.get(tool_name)
    if not tool_fn:
        raise ValueError(f"Unknown tool: {tool_name}")
    return tool_fn(**args)
```

This is the foundation of Phase 4's **Agent Architecture** — the dispatcher grows into a full orchestration layer.

---

## 🔑 `ToolCallingPipeline` Class

```python
class ToolCallingPipeline:
    def __init__(self):
        self.router   = ToolRouter()        # M1-M3
        self.executor = ToolExecutor()      # M2
        self.answerer = AnswerGenerator()   # M4

    def query(self, user_question: str) -> str:
        # Call 1: Route
        tool_call = self.router.route(user_question)

        # Execute tool
        tool_results = self.executor.execute(tool_call)

        # Call 2: Generate answer
        answer = self.answerer.generate(user_question, tool_call, tool_results)

        return answer
```

---

## 🔑 Phase 3 Success Criteria

The PRD says:

> **LLM chooses the correct tool automatically.**

Test all 3 paths in `example.py`:

| Query | Expected Tool | Expected Answer |
|---|---|---|
| "What do owners complain about Hunter 350?" | `search_reviews` | Vibrations, seat, oil leak |
| "Compare R15 V4 vs Apache RTR 310" | `compare_bikes` | Structured comparison |
| "Best sports bike under 2 lakh" | `search_products` | R15, Apache ranked |

All 3 must work without you specifying the tool manually.

---

## 🔑 What Phase 3 Enables That Phase 2 Couldn't

| Capability | Phase 2 | Phase 3 |
|---|---|---|
| Review search | ✅ but hardcoded | ✅ automatic |
| Bike comparison | ❌ manual coding per query | ✅ automatic |
| Product recommendations | ❌ not implemented | ✅ automatic |
| Query understanding | ❌ manual filters | ✅ LLM extracts |
| Multi-query expansion | ❌ always on | ✅ only when needed |

---

## 🎉 Phase 3 Complete!

After this milestone the system goes from:

> "Given these reviews, answer this question" (Phase 1-2)

to:

> "Figure out what the user needs, find it, and answer" (Phase 3)

---

## 👉 Next: Phase 4 — Agent Architecture

Phase 4 adds:
- **Intent detection node** — explicit classification before routing
- **Multi-step planning** — "I need to search for X, then compare with Y"
- **State management** — remember what tools ran and what they returned
- **Error recovery** — handle tool failures gracefully

---

## ✅ Success Check

After running `example.py` you should see:
- All 3 test queries processed automatically without manual tool selection
- Each query routed correctly (verified by the router)
- Each tool executed and returning real data
- Each answer grounded in tool results (no hallucination)
- Full pipeline timing breakdown (routing ms + execution ms + generation ms)
