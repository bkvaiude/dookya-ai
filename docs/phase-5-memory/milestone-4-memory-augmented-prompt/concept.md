# Milestone 4 — Memory-Augmented Prompt

## 🎯 Goal

Build a `MemoryPromptBuilder` that assembles the full context block injected into every LLM call — combining buffer history, entity facts, and semantic memory hits into a single, well-structured prompt section.

---

## 📖 Concept

### The Full Context Block

Without memory:
```
[System] You are a bike expert.
[User]   What about on highway?
```

With memory-augmented prompt:
```
[System] You are Dookya AI, a bike expert.

CONVERSATION HISTORY:
  User: Is Hunter 350 good for city?
  Assistant: Yes, 32 kmpl city fuel efficiency...
  User: What about on highway?

CURRENT USER CONTEXT:
  Active bike    : Royal Enfield Hunter 350
  Active use_case: highway
  Constraints    : budget: 1.5 lakh
  Preferences    : retro style

RELATED PAST DISCUSSIONS (from earlier in conversation):
  [t001] User asked about city performance → reviewed by Ravi Kumar

[User]   What about on highway?
```

This is the memory-augmented prompt. It gives the LLM full context to give a specific, grounded answer.

---

## 🔑 Three Sections of the Context Block

```python
class MemoryPromptBuilder:

    def build(self, query: str, snapshot: MemorySnapshot) -> str:
        sections = []

        # Section 1: Buffer (last N turns)
        if snapshot.buffer:
            sections.append(self._format_buffer(snapshot.buffer))

        # Section 2: Entity context (structured facts)
        if snapshot.entities:
            sections.append(self._format_entities(snapshot.entities))

        # Section 3: Semantic memory (relevant past discussions)
        if snapshot.semantic_matches:
            sections.append(self._format_semantic(snapshot.semantic_matches))

        context_block = "\n\n".join(sections)
        return self._final_prompt(context_block, query)
```

---

## 🔑 Priority Ordering

Not all context is equal. Priority (highest to lowest):

```
1. Current user message          ← always most important
2. Buffer (last 3-5 turns)       ← immediate context
3. Active entities               ← structured facts (bike, use_case, budget)
4. Semantic memory matches       ← older but relevant past discussions
```

If context exceeds token budget — truncate from the bottom (semantic matches first).

---

## 🔑 Token Budget Management

```python
MAX_CONTEXT_TOKENS = 2000   # leave room for query + answer

sections = [buffer_text, entity_text, semantic_text]
total_chars = sum(len(s) for s in sections)
token_est   = total_chars // 4

if token_est > MAX_CONTEXT_TOKENS:
    # Drop semantic matches first (least critical)
    sections = sections[:2]
```

---

## ✅ Success Check

After running `example.py` you should see:
- Three context sections assembled into one formatted block
- Token estimate calculated and printed
- Prompt with memory vs prompt without memory — side-by-side comparison
- LLM resolves "it" correctly with memory, fails without

---

## 🔗 Next Step

👉 [Milestone 5 — Semantic Memory Search](../milestone-5-semantic-memory-search/concept.md)
