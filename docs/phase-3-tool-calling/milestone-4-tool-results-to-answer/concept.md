# Milestone 4 — Tool Results → Answer

## 🎯 Goal

Learn Call 2 of the tool-calling pattern — take the raw output of a tool and use it as context to generate a clear, grounded final answer.

---

## 📖 Concept

### The Two LLM Calls — Revisited

```
Call 1 (M1-M3):  User query → LLM → {"tool": "compare_bikes", "args": {...}}
Call 2 (THIS):   Tool results → LLM → Final answer text
```

Most tutorials only show Call 1. But **Call 2 is where the answer quality is determined**.

---

## 🔑 Why Not Just Pass Raw Tool Output?

Tool outputs are structured data — not readable prose:

```python
# Raw compare_bikes() output — hard for users to read
{
    "bike_a": {"name": "R15 V4", "mileage": 45, "price": 181000, "review_summary": "..."},
    "bike_b": {"name": "Apache RTR 310", "mileage": 38, "price": 197000, "review_summary": "..."},
}

# What the user actually wants:
"The Yamaha R15 V4 offers better fuel efficiency (45 kmpl vs 38 kmpl for the RTR 310),
making it more economical for daily use. However, the RTR 310..."
```

The second LLM call converts structured tool results → natural language answer.

---

## 🔑 Result-to-Answer Prompt Pattern

Each tool has its own answer generation prompt:

### For `search_reviews`:
```
You are a bike expert. Answer the user's question using ONLY these owner reviews.

REVIEWS:
[Review 1 — Ravi Kumar, ⭐⭐, highway]
At 90-100 kmph the engine struggles...

QUESTION: Is Hunter 350 good for highway?
ANSWER:
```

### For `compare_bikes`:
```
You are a bike comparison expert. Compare the two bikes based on these results.
Present your comparison in a clear structured format.

BIKE A — R15 V4:
  Specs: ...
  Owner say: ...

BIKE B — Apache RTR 310:
  Specs: ...
  Owners say: ...

QUESTION: Which is better for sports riding?
COMPARISON:
```

### For `search_products`:
```
You are a bike advisor. Recommend bikes from this list that match the user's needs.

AVAILABLE BIKES:
  1. Yamaha R15 V4 — ₹1.81L — Sports — 45 kmpl
  2. TVS Apache RTR 160 4V — ₹1.35L — Sports — 45 kmpl

USER REQUEST: Best sports bike under 2 lakh
RECOMMENDATION:
```

---

## 🔑 Grounding Rules Still Apply

Even in Call 2, you must prevent hallucination:
- "Answer ONLY from the results above"
- "If information is not in the results, say 'I don't have that data'"
- "Do not add specs or details not provided"

---

## 🔑 Answer Quality Metrics

You can evaluate the generated answer:
- Does it reference specific data from the tool results?
- Does it directly answer the question?
- Is it free of made-up claims?

---

## ✅ Success Check

After running `example.py` you should see:
- Each of the 3 tools produces a different-style answer prompt
- The generated answers reference actual data from tool results
- Comparison answer is structured (side-by-side)
- Recommendation answer ranks bikes by fit
- Review answer cites specific reviewer names and quotes

---

## 🔗 Next Step

👉 [Milestone 5 — Full Tool Pipeline](../milestone-5-full-tool-pipeline/concept.md)
