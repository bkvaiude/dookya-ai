# Milestone 1 — Intent Classification

## 🎯 Goal

Move from Phase 3's "which tool?" to Phase 4's "what does the user actually want?" — a richer, more explicit classification that drives smarter planning.

---

## 📖 Concept

### Phase 3 vs Phase 4 Classification

```
Phase 3 Router:           Phase 4 Intent Classifier:
"Which tool?"             "What is the user's goal?"

search_reviews            → review_search (complaints? praises? use-case?)
compare_bikes             → comparison (which aspect? performance? city?)
search_products           → recommendation (budget? category? use-case?)
                          → multi_step (compare + recommend in one query)
                          → spec_lookup (factual spec question)
                          → unknown (needs clarification)
```

Phase 4's intent carries **more information** — not just the tool name, but the sub-intent, entities, constraints, and whether multiple steps are needed.

---

## 🔑 The Intent Schema

```python
@dataclass
class Intent:
    type         : str           # IntentType enum value
    bikes        : list[str]     # normalized bike names mentioned
    use_case     : str | None    # city / highway / sports / None
    sentiment    : str | None    # negative / positive / None
    aspect       : str | None    # mileage / performance / comfort / None
    max_price    : float | None  # budget in lakhs (e.g. 2.0)
    category     : str | None    # sports / retro / commuter / None
    needs_multi_step: bool       # True = requires sequential tool calls
    confidence   : float         # 0.0-1.0 classifier confidence
    raw_query    : str           # original user input
```

This is richer than Phase 3's tool call args because it captures the **full intent context** in one place.

---

## 🔑 Multi-Step Detection

The key new capability: detecting when a query requires **multiple steps**:

```
"Compare R15 vs Apache, then tell me which is better for city riding"
→ needs_multi_step = True
→ steps needed: [comparison, filter_by_city, recommend]

"What do owners complain about Hunter 350?"
→ needs_multi_step = False
→ steps needed: [review_search]
```

Multi-step queries are the bridge to Phase 7 (LangGraph).

---

## 🔑 Confidence-Based Fallback

Low confidence → ask for clarification rather than guess:

```python
if intent.confidence < 0.6:
    return "Could you clarify: are you asking about owner reviews or product specs?"
```

This prevents bad routing from producing a confident-sounding wrong answer.

---

## ✅ Success Check

After running `example.py` you should see:
- Each query classified with full Intent schema (not just tool name)
- Multi-step queries correctly flagged with `needs_multi_step=True`
- Bike names normalized via `shared/constants.py`
- **StepTimer** showing intent classification time
- Confidence scores attached to each classification

---

## 🔗 Next Step

👉 [Milestone 2 — Agent State](../milestone-2-agent-state/concept.md)
