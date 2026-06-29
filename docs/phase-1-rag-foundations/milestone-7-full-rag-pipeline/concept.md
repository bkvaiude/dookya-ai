# Milestone 7 — Full RAG Pipeline

## 🎯 Goal

Wire every component together into a working end-to-end RAG pipeline. Ask a question, get a grounded answer from Qwen3 based on real owner reviews.

---

## 📖 Concept

### The Complete Pipeline

```
User Question
     ↓
[1. Embed the Question]       ← BGE-M3 (Milestone 3)
     ↓
[2. Retrieve Relevant Chunks] ← Qdrant (Milestones 4-5)
     ↓
[3. Build the Prompt]         ← Prompt Template (Milestone 6)
     ↓
[4. Call the LLM]             ← Qwen3 8B via Ollama
     ↓
[5. Return Answer]            ← Grounded response
```

This is Phase 1's **success criterion**: the user asks _"What do owners complain about Hunter 350?"_ and gets a factual, evidence-based answer.

---

## 🔑 Ollama Integration

Ollama runs LLMs locally. It exposes a REST API:

```bash
# Start Ollama
ollama serve

# Pull Qwen3 8B
ollama pull qwen3:8b

# Test from terminal
curl http://localhost:11434/api/generate -d '{
  "model": "qwen3:8b",
  "prompt": "Hello, who are you?",
  "stream": false
}'
```

From Python using the `ollama` library:

```python
import ollama

response = ollama.chat(
    model="qwen3:8b",
    messages=[{"role": "user", "content": prompt}]
)
print(response['message']['content'])
```

---

## 🔑 The RAGPipeline Class

In `example.py` we create a `RAGPipeline` class that encapsulates all the steps. This is the precursor to what will become a proper FastAPI service.

```python
pipeline = RAGPipeline()
answer = pipeline.query("What do owners complain about Hunter 350?")
```

---

## 🔑 Streaming vs Non-Streaming

| Mode | Behaviour | Best For |
|---|---|---|
| Non-streaming | Waits for full response | Simple scripts |
| Streaming | Token-by-token output | Real-time UI (Phase 1+) |

In Phase 1, we use **non-streaming** for simplicity.

---

## 🔑 Observability — Log Everything

During development, always log:
- What query was received
- What chunks were retrieved (and their scores)
- What prompt was built (truncated)
- How long each step took
- The final answer

This debugging habit is essential for Phase 2 (Retrieval Evaluation).

---

## ✅ Phase 1 Success Criteria

The PRD says Phase 1 is complete when:

> User asks: **"What do owners complain about Hunter 350?"**  
> System retrieves relevant reviews and **answers correctly**.

Run `example.py` and verify the answer mentions:
- ✅ Vibrations at highway speeds
- ✅ Seat discomfort
- ✅ Small fuel tank (for highway)
- ✅ Or other real complaints from the reviews

If the answer is grounded in real reviews and not hallucinated — **Phase 1 is done!** 🎉

---

## 📦 Install Dependencies

```bash
pip install qdrant-client sentence-transformers ollama
```

---

## 🔗 Phase 1 Complete!

Congratulations — you now understand the complete RAG pipeline:

```
Data → Chunk → Embed → Store → Retrieve → Prompt → Generate → Answer
```

👉 Next: [Phase 2 — Advanced Retrieval](../../phase-2-advanced-retrieval/README.md)
