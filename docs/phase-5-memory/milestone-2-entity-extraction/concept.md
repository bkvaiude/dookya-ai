# Milestone 2 — Entity Extraction

## 🎯 Goal

After each user turn, use the LLM to extract structured entities — bike names, use cases, sentiments, and user preferences. These entities become the **semantic context** that outlasts the raw conversation buffer.

---

## 📖 Concept

### Why Extract Entities?

The buffer stores raw text. Entity memory stores **structured facts**:

```
Turn 1: "Is Hunter 350 good for city?"
Buffer: raw text
Entity: {type: "bike",     value: "Royal Enfield Hunter 350"}
        {type: "use_case", value: "city"}

Turn 3: "What about on highway?"
Buffer: includes Turn 1-3
Entity: {type: "use_case", value: "highway"}  ← updated

Turn 4: "My budget is 1.5 lakh"
Entity: {type: "constraint", value: "budget: 1.5 lakh"}

Turn 5: "I prefer retro style"
Entity: {type: "preference", value: "retro style"}
```

Later, "suggest something for me" uses ALL entity context (bike type + budget + style) — even if those turns are no longer in the buffer window.

---

## 🔑 The Extraction Schema

```python
# LLM extracts this JSON from each user turn
{
  "bike_names"   : ["Hunter 350"],         # normalize → "Royal Enfield Hunter 350"
  "use_case"     : "city",                 # city | highway | sports | null
  "sentiment"    : "neutral",              # positive | negative | neutral | null
  "preferences"  : ["retro style"],        # free-text preferences
  "constraints"  : ["budget 1.5 lakh"],    # budget | category | feature
  "nothing_new"  : false                   # true if no new entities in this turn
}
```

---

## 🔑 Entity Update Rules

Entities follow merge semantics — not replace:

```python
# Use-case: replace with latest (user changed their mind)
existing: {type: "use_case", value: "city"}
new:      {type: "use_case", value: "highway"}
→ result: {type: "use_case", value: "highway"}  ← REPLACED

# Bikes: accumulate (user asks about multiple bikes)
existing: {type: "bike", value: "Hunter 350"}
new:      {type: "bike", value: "Yamaha R15 V4"}
→ result: BOTH kept  ← ACCUMULATED, last one = "active bike"

# Preferences: accumulate (user keeps adding)
existing: {type: "preference", value: "retro style"}
new:      {type: "preference", value: "low seat height"}
→ result: BOTH kept  ← ACCUMULATED
```

---

## 🔑 Fast Path — Skip Extraction

Not every turn has new entities. "Tell me more" or "And?" carry no new info:

```python
# LLM outputs nothing_new=true → skip expensive extraction
if entities.nothing_new:
    return []   # no storage, no Qdrant write

# Saves: ~1,200ms LLM call per empty turn
```

Detect with a cheap heuristic before the LLM call:
```python
SHORT_TURNS = {"ok", "and?", "tell me more", "go on", "yes", "no", "thanks"}
if query.lower().strip() in SHORT_TURNS:
    return []   # skip without even calling LLM
```

---

## ✅ Success Check

After running `example.py` you should see:
- Each user turn produces extracted entities as JSON
- `normalize_bike()` applied before storing bike entities
- "What about highway?" correctly updates `use_case` entity
- "Tell me more" triggers fast-path skip (no LLM extraction call)
- All entities for the session printed at end

---

## 🔗 Next Step

👉 [Milestone 3 — Entity Memory Store (SQLite)](../milestone-3-entity-memory-store/concept.md)
