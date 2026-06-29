# Milestone 3 — Planning Node

## 🎯 Goal

Build a **PlannerNode** where the LLM writes an explicit, ordered execution plan before any tools run. The plan is stored in AgentState for the ExecutionNode to follow.

---

## 📖 Concept

### Why Plan Before Acting?

Phase 3 was reactive — one query, one tool, one answer. The agent had no foresight.

A planning agent *thinks before acting*:

```
Without planning (Phase 3):
  Query → Route to 1 tool → Execute → Answer

With planning (Phase 4):
  Query → Classify intent → Write plan → Execute plan step-by-step → Answer

Example plan for "Compare R15 vs Apache for city, then recommend":
  Step 1: compare_bikes(R15 V4, Apache RTR 310)              ← no deps
  Step 2: search_reviews(R15 V4, use_case="city")            ← no deps
  Step 3: search_reviews(Apache RTR 310, use_case="city")    ← no deps
  Step 4: generate_recommendation(winner=step1, city_reviews=steps2+3)  ← depends on 1,2,3
```

---

## 🔑 The Planner Prompt

The planner gets the intent as input and outputs a JSON plan:

```
You are a planning agent for a bike AI.
Given the user's intent, write a step-by-step execution plan.

Intent: {
  "type": "multi_step",
  "bikes": ["Yamaha R15 V4", "TVS Apache RTR 310"],
  "use_case": "city"
}

Available tools:
  - search_reviews(bike_name, use_case, sentiment)
  - compare_bikes(bike_a, bike_b, aspect)
  - search_products(category, max_price_lakh)
  - generate_answer(context, question)

Output plan as JSON:
[
  {"step": 1, "tool": "compare_bikes", "args": {...}, "depends_on": [], "purpose": "..."},
  {"step": 2, "tool": "search_reviews", "args": {...}, "depends_on": [], "purpose": "..."},
  ...
]
```

---

## 🔑 Plan Validation

Before executing, validate:
- Every required arg is present
- Step dependencies reference valid step IDs
- No circular dependencies

```python
def validate_plan(plan: list[PlanStep]) -> list[str]:
    errors = []
    step_ids = {s.step_id for s in plan}
    for step in plan:
        for dep in step.depends_on:
            if dep not in step_ids:
                errors.append(f"Step {step.step_id} depends on unknown step {dep}")
    return errors
```

---

## 🔑 Single-Step vs Multi-Step Plans

```python
# Single-step intent → minimal plan
if not intent.needs_multi_step:
    plan = [PlanStep(1, "search_reviews", {bike_name: ..., sentiment: ...})]

# Multi-step → LLM writes the plan
else:
    plan = llm_generate_plan(intent)
```

Simple queries don't need the LLM to plan — it's wasteful. The planner node detects this and takes the fast path.

---

## ✅ Success Check

After running `example.py` you should see:
- Simple query → plan generated WITHOUT an LLM call (fast path)
- Complex multi-step query → LLM generates a JSON plan
- Plan printed step-by-step with dependencies
- Plan stored in `state.plan`
- StepTimer showing: fast-path plan < 5ms, LLM plan ~1-2s

---

## 🔗 Next Step

👉 [Milestone 4 — Multi-Step Execution](../milestone-4-multi-step-execution/concept.md)
