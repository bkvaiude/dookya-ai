# Milestone 2 — Single Tool: Review Search

## 🎯 Goal

Wire the LLM's tool selection output directly into the Phase 2 retrieval pipeline. The LLM extracts `bike_name`, `use_case`, and `sentiment` — your code uses them as retrieval parameters.

---

## 📖 Concept

### This is Where Phase 2 and Phase 3 Connect

```
Phase 2 (manual):
  You hardcoded: search_reviews("Royal Enfield Hunter 350", use_case="highway")

Phase 3 (automatic):
  User: "Is Hunter 350 reliable on highways?"
  LLM:  {"tool": "search_reviews", "args": {"bike_name": "Royal Enfield Hunter 350", "use_case": "highway"}}
  Your code: search_reviews(**args)  ← same function, automatically called!
```

The extraction that you previously did by hand is now done by the LLM.

---

## 🔑 The `search_reviews` Tool Implementation

```python
def search_reviews(
    bike_name: str,
    use_case: str | None = None,
    sentiment: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    """
    The actual tool implementation — calls Phase 2 hybrid retrieval
    with the LLM-extracted parameters as Qdrant filters.
    """
    # Build metadata filter from LLM-extracted args
    filter_conditions = [
        FieldCondition(key="bike_name", match=MatchValue(value=bike_name))
    ]
    if use_case:
        filter_conditions.append(
            FieldCondition(key="use_case", match=MatchValue(value=use_case))
        )
    if sentiment == "negative":
        filter_conditions.append(
            FieldCondition(key="rating", range=Range(lte=3))
        )
    elif sentiment == "positive":
        filter_conditions.append(
            FieldCondition(key="rating", range=Range(gte=4))
        )

    # Use Phase 2 hybrid retrieval with these filters
    return hybrid_retrieve(query=bike_name + " " + (use_case or ""), filter=...)
```

---

## 🔑 Argument Normalization

The LLM might output `"hunter 350"` when Qdrant expects `"Royal Enfield Hunter 350"`. You need a normalization layer:

```python
BIKE_NAME_MAP = {
    "hunter 350"       : "Royal Enfield Hunter 350",
    "hunter"           : "Royal Enfield Hunter 350",
    "r15"              : "Yamaha R15 V4",
    "r15 v4"           : "Yamaha R15 V4",
    "apache rtr 160"   : "TVS Apache RTR 160 4V",
    "rtr 160 4v"       : "TVS Apache RTR 160 4V",
}

def normalize_bike_name(raw: str) -> str:
    return BIKE_NAME_MAP.get(raw.lower().strip(), raw)
```

This is a simple fuzzy lookup — in Phase 4 (Agent), this becomes a proper entity recognition step.

---

## 🔑 Handling Missing Arguments

The LLM might omit optional args. You must handle `None` gracefully:

```python
args = tool_call.get("args", {})

bike_name = args.get("bike_name")       # required — if None, error
use_case  = args.get("use_case")        # optional — None means "all"
sentiment = args.get("sentiment", "all")  # optional with default
```

---

## 🔑 The Execute → Observe Pattern

```
1. LLM selects tool + args  (Call 1)
2. Your code executes tool  (Python)
3. LLM observes results     (Call 2 — generates final answer)
```

In this milestone, you learn Step 2 — actually running the tool and inspecting what it returns.

---

## ✅ Success Check

After running `example.py` you should see:
- Query → LLM extracts `bike_name`, `use_case`, `sentiment`
- Those args passed directly to `search_reviews()` function
- Function returns relevant chunks from Qdrant
- Chunks are the same quality as Phase 2 filtered retrieval
- Different queries produce different filter combinations

---

## 🔗 Next Step

👉 [Milestone 3 — Multi-Tool Router](../milestone-3-multi-tool-router/concept.md)
