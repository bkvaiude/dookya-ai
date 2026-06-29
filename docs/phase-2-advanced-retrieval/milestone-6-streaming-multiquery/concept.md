# Milestone 6 — Streaming Responses + Multi-Query Retrieval

## 🎯 Goal

Learn two UX/recall improvements:
1. **Streaming** — show the LLM answer token-by-token so the user sees progress immediately
2. **Multi-query** — generate query variants to retrieve more relevant chunks

---

## 📖 Concept

### Part A — Streaming Responses

#### The Problem

In Phase 1, generation takes 100-500 seconds. The user sees nothing for that entire time — terrible UX.

**Streaming** sends tokens as they are generated:

```
Without streaming:          With streaming:
[wait 100 seconds]          "Based on owner reviews..."  ← appears in 2s
"Based on owner reviews,    "...Arjun Mehta reports..."  ← appears in 5s
Arjun Mehta reports..."     "...vibrations above 80kmph" ← appears in 8s
← all at once at 100s       ...continues token by token
```

Users perceive streaming as much faster even if total time is the same.

#### Ollama Streaming API

```python
import ollama

# stream=True returns a generator
stream = ollama.chat(
    model="qwen3:8b",
    messages=[{"role": "user", "content": prompt}],
    stream=True,
)

# Iterate over chunks as they arrive
for chunk in stream:
    token = chunk["message"]["content"]
    print(token, end="", flush=True)  # flush=True ensures immediate display
```

#### Handling the `thinking` Field

Qwen3 has a chain-of-thought `thinking` field before the final answer. You typically want to skip it in production:

```python
for chunk in stream:
    # Qwen3-specific: skip internal thinking
    if chunk.get("message", {}).get("thinking"):
        continue
    token = chunk["message"]["content"]
    print(token, end="", flush=True)
```

---

### Part B — Multi-Query Retrieval

#### The Problem

A single query embedding captures one perspective. But a question like:

> "Is Hunter 350 good for daily use?"

Could retrieve more relevant chunks if we also search for:
- "Hunter 350 city commuting experience"
- "Royal Enfield 350 everyday riding review"
- "Hunter 350 pros cons daily rider"

#### Multi-Query Steps

```
1. User query → LLM generates 3-4 query variants
2. Embed ALL variants
3. Retrieve top-K for EACH variant
4. MERGE all results
5. DEDUPLICATE (same chunk from multiple queries)
6. RERANK deduplicated set
7. Take final top-K → LLM context
```

#### LLM-Generated Query Expansion

```python
expansion_prompt = f"""Generate 3 different search queries to retrieve 
relevant bike reviews that would help answer: "{user_question}"

Output ONLY the queries, one per line, no numbering or explanation."""

queries = llm(expansion_prompt).split("\n")
```

---

## 🔑 Deduplication

When merging results from multiple queries, the same chunk may appear multiple times. You must deduplicate by `chunk_id`:

```python
seen = set()
unique_chunks = []
for chunk in all_retrieved:
    if chunk.chunk_id not in seen:
        seen.add(chunk.chunk_id)
        unique_chunks.append(chunk)
```

---

## 🔑 When to Use Multi-Query

| Scenario | Use Multi-Query? |
|---|---|
| Broad question ("is it good for city?") | ✅ High recall needed |
| Specific lookup ("8000km oil leak") | ❌ Single query is precise enough |
| Comparison question ("R15 vs RTR 310") | ✅ Multiple aspects needed |
| Simple factual ("what is mileage?") | ❌ Overkill |

---

## ✅ Success Check

After running `example.py` you should see:
- Streaming output printing token-by-token (not all at once)
- 3 query variants generated for one question
- More unique chunks retrieved via multi-query vs single query
- Final deduplication + reranking producing the best context

---

## 🎉 Phase 2 Complete!

After finishing all 6 milestones you will have built:

```
Phase 1 (Basic RAG):
  Question → Dense Embed → Retrieve Top-3 → Prompt → Answer

Phase 2 (Advanced RAG):
  Question → Multi-Query → Hybrid Retrieve (Dense+BM25) → Metadata Filter
          → RRF Fusion → Rerank (Cross-Encoder) → Precision@K Evaluated
          → Streaming Answer
```

👉 Next: [Phase 3 — Tool Calling](../../phase-3-tool-calling/README.md)
