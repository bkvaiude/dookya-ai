# Milestone 3 — Multi-Tool Router

## 🎯 Goal

Extend the router from M1 to pick between **all 3 tools** — and learn what happens when the LLM picks the wrong one, and how to recover.

---

## 📖 Concept

### The Routing Decision Tree

```
User Query
    ↓
Does query mention two bikes + "compare/vs/or"?
    → YES → compare_bikes(bike_a, bike_b)
    → NO  ↓
Does query mention a specific bike name?
    → YES → search_reviews(bike_name, ...)
    → NO  ↓
Does query ask for recommendations/best/suggest?
    → YES → search_products(category, max_price, use_case)
    → NO  → search_reviews (default / best guess)
```

This is exactly what the LLM learns from tool descriptions. But the LLM isn't perfect — sometimes it picks wrong.

---

## 🔑 Ambiguous Queries

Some queries are genuinely ambiguous:

| Query | Correct Tool | Why Ambiguous |
|---|---|---|
| "Hunter 350 vs R15" | `compare_bikes` | Two bikes → comparison |
| "Best bike under 2 lakh" | `search_products` | No specific bike → recommend |
| "Is Hunter 350 good?" | `search_reviews` | Specific bike, subjective |
| "Compare city bikes" | `search_products` | "compare" but no two bikes named |

The LLM handles most of these correctly, but not all.

---

## 🔑 Fallback Strategies

When the LLM picks wrong or returns invalid JSON:

```python
# Strategy 1: Retry with more explicit prompt
if not validate_tool_call(tool_call):
    tool_call = retry_with_clarification(query)

# Strategy 2: Default fallback
if not tool_call:
    tool_call = {"tool": "search_reviews", "args": {"bike_name": extract_bike_name(query)}}

# Strategy 3: Ask user to clarify
if ambiguous_score > threshold:
    return "Could you tell me which bike you're asking about?"
```

---

## 🔑 Tool Call Confidence

You can ask the LLM to output a confidence score:

```json
{
  "tool": "search_reviews",
  "args": {"bike_name": "Hunter 350"},
  "confidence": 0.9,
  "reasoning": "Query asks about owner complaints → review search"
}
```

Low confidence → trigger fallback or ask for clarification.

---

## 🔑 The `compare_bikes` Tool

This tool is fundamentally different from `search_reviews`:
- It needs **two** retrieval calls (one per bike)
- It needs **structured** spec data (not just reviews)
- Its output is a **comparison dict**, not a list of chunks

```python
def compare_bikes(bike_a: str, bike_b: str, aspect: str = "overall") -> dict:
    return {
        "bike_a": {"name": bike_a, "specs": {...}, "review_summary": "..."},
        "bike_b": {"name": bike_b, "specs": {...}, "review_summary": "..."},
        "winner": {"aspect": "performance", "bike": bike_a},
    }
```

---

## ✅ Success Check

After running `example.py` you should see:
- 8 different queries routed to the correct tool
- Confidence scores shown for each decision
- Ambiguous queries handled with fallback
- The `compare_bikes` path correctly extracts `bike_a` and `bike_b`
- Routing accuracy ≥ 7/8

---

## 🔗 Next Step

👉 [Milestone 4 — Tool Results → Answer](../milestone-4-tool-results-to-answer/concept.md)
