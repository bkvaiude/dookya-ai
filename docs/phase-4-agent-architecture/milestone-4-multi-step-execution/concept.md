# Milestone 4 — Multi-Step Execution

## 🎯 Goal

Build an **ExecutionNode** that runs plan steps in order, passes results between dependent steps, stores all results in AgentState, and handles tool failures gracefully.

---

## 📖 Concept

### Sequential Execution with Dependency Passing

```python
plan = [
    Step 1: compare_bikes(R15, Apache)         ← runs first
    Step 2: search_reviews(winner, use_case=city)  ← needs Step 1 result to know "winner"
    Step 3: generate_answer(all results)        ← needs Steps 1 + 2
]

executor.run(plan):
    result_1 = compare_bikes(...)
    # Extract winner from result_1.data
    result_2 = search_reviews(bike_name=result_1.data["winner"], ...)
    result_3 = generate_answer(context=[result_1, result_2])
```

The key is **context injection** — how does Step 2 know what Step 1 found?

---

## 🔑 Result Context Passing

After each step, results are available by step ID:

```python
context = {}   # step_id → result data

for step in plan:
    # Inject results from dependency steps
    enriched_args = {**step.args}
    for dep_id in step.depends_on:
        dep_result = context[dep_id]
        enriched_args["context"] = dep_result  # pass to next tool

    result = execute_tool(step.tool, enriched_args)
    context[step.step_id] = result.data
```

---

## 🔑 Error Recovery Per Step

When one step fails, the agent should:
1. Log the error in AgentState
2. Attempt a retry (up to 2x)
3. If still failing — skip the step and continue with remaining steps
4. Note in final_answer that some data may be missing

```python
for attempt in range(MAX_RETRIES):
    try:
        result = execute_tool(step)
        break
    except Exception as e:
        if attempt == MAX_RETRIES - 1:
            state.error = f"Step {step.step_id} failed: {e}"
            # Continue with remaining steps, not abort
```

---

## 🔑 Timing Per Step

Every tool call gets its own timer entry — critical for identifying bottlenecks:

```
Step 1 — compare_bikes:    85ms   🟢 (Qdrant)
Step 2 — search_reviews:   92ms   🟢 (Qdrant)
Step 3 — generate_answer: 47s     🔴 (LLM — bottleneck!)
```

---

## ✅ Success Check

After running `example.py` you should see:
- Multi-step plan executed in order
- Step 2 uses result from Step 1 (dependency injection working)
- Each tool step timed individually
- A simulated failure handled gracefully (retry → fallback → continue)
- Full results stored in AgentState

---

## 🔗 Next Step

👉 [Milestone 5 — Performance Logger](../milestone-5-performance-logger/concept.md)
