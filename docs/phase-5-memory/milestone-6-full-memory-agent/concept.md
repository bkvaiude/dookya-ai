# Milestone 6 — Full Memory Agent (MemoryAgent)

## 🎯 Goal

Combine all three memory tiers into a `MemoryAgent` that handles multi-turn conversations — remembering context across turns, extracting entities, searching past discussions, and generating grounded answers.

---

## 📖 What MemoryAgent Assembles

```
Turn N arrives:
  1. Buffer tier (M1)        — inject last 5 turns into context
  2. Entity tier (M2/M3)     — extract + store + inject active entities
  3. Semantic tier (M5)      — search past turns for similar discussions
  4. Prompt assembly (M4)    — combine all 3 tiers into context block
  5. Phase 4 BikeAgent       — route + execute + generate answer
  6. Store turn (M3/M5)      — save new turns to SQLite + Qdrant
  7. Timer trace (Phase 4)   — full StepTimer for every step
```

---

## 🔑 MemoryAgent.chat() — The New Interface

Phase 4 had `agent.query(question)` — single turn.

Phase 5 has `agent.chat(question, session_id)` — multi-turn:

```python
agent = MemoryAgent()

# Turn 1
resp = agent.chat("Is Hunter 350 good for city?", session_id="sess_001")

# Turn 2 — agent remembers Hunter 350 automatically
resp = agent.chat("What about on highway?", session_id="sess_001")

# Turn 3 — agent uses semantic search to find reviewer names from Turn 1
resp = agent.chat("Who complained about vibrations?", session_id="sess_001")

# Turn 4 — resolves "it" from entity memory (Hunter 350)
resp = agent.chat("Compare it with R15 V4", session_id="sess_001")

# Turn 5 — summarises conversation using buffer
resp = agent.chat("What have we discussed so far?", session_id="sess_001")
```

---

## 🔑 Phase 5 Success Criteria

From PRD:

> **Agent remembers context across turns.**

All 5 test turns above must work correctly without the user re-specifying the bike.

---

## 🔑 Write Path — After Each Turn

```
User turn arrives → extracted entities (M2) → saved to SQLite (M3)
Agent answer generated → turn stored in buffer (M1) + Qdrant (M5)
```

Qdrant write happens AFTER answer — doesn't block the user response.

---

## 🎉 Phase 5 Complete!

```
Phase 3: LLM picks the right tool automatically
Phase 4: Agent has intent, plan, state, and timing
Phase 5: Agent remembers conversations across turns
Phase 6: MCP — external tool integration    ← NEXT
```

---

## ✅ Success Check

After running `example.py` you should see:
- 5-turn conversation handled correctly
- Turn 2 ("What about highway?") resolved to Hunter 350 from buffer
- Turn 3 ("Who complained?") uses semantic search to find reviewer names
- Turn 4 ("Compare it with R15") resolves "it" from entity memory
- Full `ExecutionTrace` for each turn (Phase 4 pattern)
- End-of-session: all stored entities printed

---

## 🚀 What Phase 6 (MCP) Adds

Phase 5 limitation: the agent only knows what the user told it.

MCP adds:
- `fetch_live_price(bike_name)` — real-time price from dealer API
- `search_youtube_reviews(bike_name)` — video review summaries
- `get_dealership_locations(city)` — nearest dealer
- Any external tool, any protocol — via MCP standard
