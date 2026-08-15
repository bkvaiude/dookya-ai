# Milestone 1 — Conversation Buffer

## 🎯 Goal

Store the last N turns of a conversation in memory and inject them into the agent's context so it can understand pronouns like "it", "that bike", "the one you mentioned".

---

## 📖 Concept

### What is a Conversation Buffer?

The simplest form of memory — a sliding window over the last N exchanges:

```
Buffer (max_turns=5):
  Turn 1: User: "Is Hunter 350 good for city?"
  Turn 2: Assistant: "Yes, owners report 32 kmpl in city..."
  Turn 3: User: "What about highway?"          ← needs Turn 1-2 to understand "it"
  Turn 4: Assistant: "Highway touring is a weakness..."
  Turn 5: User: "Who complained about vibrations?"  ← needs Turn 3-4

When Turn 6 arrives:  FIFO drop Turn 1, add Turn 6.
```

---

## 🔑 Buffer as Prompt Context

The buffer is injected at the top of every LLM call:

```
[WITHOUT MEMORY]
System: You are a bike expert.
User: What about on highway?
→ LLM: "What bike are you asking about?" ← confused

[WITH BUFFER]
System: You are a bike expert.
Conversation so far:
  User: Is Hunter 350 good for city?
  Assistant: Yes, 32 kmpl in city...
User: What about on highway?
→ LLM: "For the Hunter 350 on highways, owner Ravi Kumar reports..."  ← correct!
```

---

## 🔑 The FIFO Window

```python
class ConversationBuffer:
    def __init__(self, max_turns: int = 10):
        self._turns: deque[ConversationTurn] = deque(maxlen=max_turns * 2)
        # maxlen*2 because each exchange = 1 user turn + 1 assistant turn

    def add(self, turn: ConversationTurn):
        self._turns.append(turn)         # auto-drops oldest when full

    def as_text(self) -> str:
        return "\n".join(t.to_text() for t in self._turns)

    def last_user_turn(self) -> ConversationTurn | None:
        for t in reversed(self._turns):
            if t.role == "user":
                return t
        return None
```

`deque(maxlen=N)` is the Python idiom for FIFO with a fixed window — constant time push/pop.

---

## 🔑 Coreference Resolution

The most practical use of the buffer:

```
Turn 1: "Is Hunter 350 good for city?"     → stores context: bike=Hunter 350
Turn 2: "What about highway?"              → "what" = Hunter 350 (resolve from buffer)
Turn 3: "Is the seat comfortable on it?"  → "it" = Hunter 350 (resolve from buffer)
```

You don't need a full coreference model — injecting the buffer into the prompt is enough. The LLM resolves "it" from context automatically.

---

## 🔑 Token Budget

The buffer consumes tokens. On Qwen3:8b (context window: 32k tokens):

```
Buffer turn ≈ 30-80 tokens
Buffer (10 turns) ≈ 300-800 tokens
BGE-M3 retrieved chunks ≈ 500-1000 tokens
System prompt ≈ 200 tokens
Answer ≈ 200-500 tokens
──────────────────────────────────
Total ≈ 1,200-2,500 tokens  ← well within 32k limit
```

Token budget becomes critical in Phase 9 (production) with hundreds of turns.

---

## ✅ Success Check

After running `example.py` you should see:
- 5-turn conversation stored in buffer
- Buffer content printed as formatted text
- FIFO drop demonstrated (oldest turn removed when buffer is full)
- Buffer injected into a prompt — LLM correctly resolves "it" to Hunter 350
- `StepTimer` logging buffer read/write times

---

## 🔗 Next Step

👉 [Milestone 2 — Entity Extraction](../milestone-2-entity-extraction/concept.md)
