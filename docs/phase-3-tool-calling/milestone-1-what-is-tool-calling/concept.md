# Milestone 1 — What is Tool Calling?

## 🎯 Goal

Understand what tool calling is, why it exists, and how an LLM outputs a structured function call instead of free text.

---

## 📖 Concept

### The Fundamental Shift

In Phases 1 and 2, you told the system *how* to retrieve. The LLM only generated the final text answer.

In Phase 3, the LLM is also **the decision-maker**. It reads your question and outputs a *function call* — telling the system which tool to run and with what arguments.

```
Phase 1-2 (hardcoded):       Phase 3 (LLM decides):
User question                User question
    ↓                            ↓
[Always: hybrid search]      [LLM: "which tool do I need?"]
    ↓                            ↓
LLM generates answer         [LLM outputs]: {"tool": "compare_bikes", "args": {...}}
                                 ↓
                             [Your code runs compare_bikes()]
                                 ↓
                             LLM generates answer from tool results
```

---

## 🔑 Tool = Function with a Schema

A **tool** is just a Python function described to the LLM in JSON schema format:

```python
# The actual Python function
def search_reviews(bike_name: str, use_case: str = None) -> list:
    """Search owner reviews for a bike."""
    ...

# The schema you give to the LLM (so it knows what the function does)
SEARCH_REVIEWS_SCHEMA = {
    "name": "search_reviews",
    "description": "Search owner reviews for a specific bike. Use this when the user asks about owner experiences, complaints, problems, or real-world usage.",
    "parameters": {
        "type": "object",
        "properties": {
            "bike_name": {
                "type": "string",
                "description": "The exact bike name to search reviews for. E.g. 'Royal Enfield Hunter 350'"
            },
            "use_case": {
                "type": "string",
                "enum": ["city", "highway", "sports", null],
                "description": "Filter reviews by riding context. Null means all reviews."
            }
        },
        "required": ["bike_name"]
    }
}
```

The LLM reads the `description` field to understand when and how to call the function.

---

## 🔑 Structured Output — Forcing JSON

The LLM must output valid JSON for tool calling to work. You force this with Ollama's `format` parameter:

```python
response = ollama.chat(
    model="qwen3:8b",
    messages=[{"role": "user", "content": prompt}],
    format="json",        # ← Forces JSON output
)
# response["message"]["content"] is guaranteed to be parseable JSON
import json
tool_call = json.loads(response["message"]["content"])
```

Without `format="json"`, the LLM might output:
> "I'll call search_reviews with bike_name='Hunter 350'..."

With `format="json"`:
```json
{"tool": "search_reviews", "args": {"bike_name": "Hunter 350", "use_case": null}}
```

---

## 🔑 The Tool Calling Prompt

The prompt must:
1. List all available tools with their schemas
2. Tell the LLM to output ONLY a JSON tool call
3. Give an example of the expected output format

```
You are a tool router. Given the user's query, decide which tool to call.

Available tools:
- search_reviews(bike_name, use_case): Search owner reviews
- compare_bikes(bike_a, bike_b): Compare two bikes
- search_products(category, max_price): Find bikes by criteria

Output ONLY valid JSON in this format:
{"tool": "<tool_name>", "args": {<arguments>}}

User query: "What do owners complain about Hunter 350?"
```

---

## 🔑 The Three Phases of a Tool Call

```
Phase A — Selection:     LLM reads query → picks tool + args
Phase B — Execution:     Your Python code runs the tool
Phase C — Generation:    LLM reads tool results → writes final answer
```

This is a 2-LLM-call pattern:
- Call 1: "Which tool and what args?" (fast, cheap)
- Call 2: "Given these results, write the answer" (slow, full response)

---

## 🔑 Why Tool Descriptions Matter So Much

The LLM *only* reads descriptions to decide. If your description is bad, the LLM picks the wrong tool.

```python
# BAD description — too vague
"description": "Gets information about bikes"

# GOOD description — tells LLM exactly when to use it
"description": "Search OWNER REVIEWS for complaints, problems, experiences, and real-world usage. 
                Use when the user asks 'what do owners say', 'common problems', 'is it reliable'."
```

---

## ✅ Success Check

After running `example.py` you should see:
- The 3 tool schemas printed in full
- A test prompt asking about "Hunter 350 complaints"
- The LLM outputting valid JSON: `{"tool": "search_reviews", "args": {...}}`
- The JSON parsed successfully into a Python dict
- Tool selection correct for 5 different test queries

---

## 🔗 Next Step

👉 [Milestone 2 — Single Tool: Review Search](../milestone-2-single-tool-review-search/concept.md)
