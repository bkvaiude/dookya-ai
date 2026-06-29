# Milestone 6 — Prompt Construction

## 🎯 Goal

Learn how to craft effective prompts that combine retrieved context with the user's question to get grounded, accurate responses from an LLM.

---

## 📖 Concept

### The RAG Prompt Pattern

A RAG prompt has three sections:

```
[System Instruction]
You are a bike expert. Answer only from the context below. 
If the answer is not in the context, say "I don't know."

[Context Block]
--- Review by Ravi Kumar (Rating: ⭐⭐) ---
At 90-100 kmph the engine struggles and vibrations get intense.
Fuel tank is small — you need to stop every 200km.

--- Review by Arjun Mehta (Rating: ⭐⭐⭐) ---
Significant vibrations above 80 kmph on the highway.

[User Question]
What do owners complain about Hunter 350?
```

The LLM reads the context and answers **only from what's there**.

---

## 🔑 Why Prompt Construction Matters

### Bad Prompt (no grounding):
```
User: What do owners complain about Hunter 350?
LLM: [Makes up problems based on training data — may hallucinate!]
```

### Good RAG Prompt (grounded):
```
User: What do owners complain about Hunter 350?
Context: [Actual owner reviews retrieved from Qdrant]
LLM: [Answers specifically from the real reviews — no hallucination]
```

---

## 🔑 Prompt Engineering Principles

| Principle | Why It Matters |
|---|---|
| **Clear role** | Tell the LLM what persona to adopt |
| **Explicit source constraint** | "Answer ONLY from the context" prevents hallucination |
| **Graceful failure** | "Say I don't know if not in context" is critical |
| **Source attribution** | Include reviewer name and rating for credibility |
| **Concise context** | Don't dump all 50 chunks — use top 3-5 |

---

## 🔑 Context Window Awareness

Every LLM has a **context window** — the maximum amount of text it can process at once.

```
Qwen3 8B context window: ~32,000 tokens (≈ 24,000 words)

Typical prompt:
  System instruction:  ~100 tokens
  Retrieved context:   ~800 tokens (3-5 chunks × ~160 tokens each)
  User question:       ~20 tokens
  Total:               ~920 tokens  ← well within limit ✅
```

---

## 🔑 Prompt Templates

A **template** is a reusable prompt with placeholders:

```python
template = """
You are a bike expert assistant.
Answer the user's question ONLY using the provided reviews.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:
"""

prompt = template.format(context=context_text, question=user_question)
```

---

## ✅ Success Check

After running `example.py` you should see:
- Multiple prompt templates compared side-by-side
- A well-structured final prompt ready to send to Ollama
- Understanding of how context quality affects the prompt

---

## 🔗 Next Step

👉 [Milestone 7 — Full RAG Pipeline](../milestone-7-full-rag-pipeline/concept.md)
