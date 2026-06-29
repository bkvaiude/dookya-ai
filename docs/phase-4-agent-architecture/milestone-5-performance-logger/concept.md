# Milestone 5 — Performance Logger

## 🎯 Goal

Build a structured `ExecutionTrace` that logs every agent step with timing, inputs, outputs, and bottleneck identification — the local observability layer before LangSmith (Phase 7).

---

## 📖 Concept

### Why This Matters on Local Hardware

Your RTX 3050 (6GB) runs Qwen3:8b while also loading BGE-M3. The result:

```
Typical Phase 3 timings (local, WSL2):
  Embedding (BGE-M3)         : ~30ms    🟢 fast
  Qdrant retrieval           : ~80ms    🟢 fast
  Intent classification LLM : ~1,500ms 🟡 medium
  Answer generation LLM     : ~47,000ms 🔴 SLOW
```

Without a performance logger you'd never notice that 98% of wall-clock time is in the LLM — and you can't improve what you don't measure.

---

## 🔑 ExecutionTrace vs StepTimer

```
StepTimer:      measures one operation (context manager)
ExecutionTrace: aggregates ALL timers from one agent run + renders report
```

```python
# StepTimer: fine-grained step measurement
timer = StepTimer("intent_node")
with timer.step("classify_intent"): ...

# ExecutionTrace: collects all timers, produces the big picture
trace = ExecutionTrace(query="...")
trace.add_timer("intent_node", timer_1)
trace.add_timer("execution_node", timer_2)
trace.add_timer("response_node", timer_3)
trace.report()   # full table + bottleneck + recommendations
```

---

## 🔑 Trace Output Format

```
⏱️  FULL EXECUTION TRACE
  Query: "Compare R15 vs Apache for city riding"
  
  ┌─────────────────────────────┬──────────────┬──────────┐
  │ Node/Step                   │ Time         │ % Total  │
  ├─────────────────────────────┼──────────────┼──────────┤
  │ intent_classify             │      1,241ms │    2.5%  │
  │ normalize_bike_name         │          1ms │    0.0%  │
  │ fast_plan_build             │          2ms │    0.0%  │
  │ step_1_compare_bikes        │         85ms │    0.2%  │
  │ step_2_search_reviews       │         92ms │    0.2%  │
  │ generate_answer             │     47,320ms │   97.1%  │
  ├─────────────────────────────┼──────────────┼──────────┤
  │ TOTAL                       │     48,741ms │  100.0%  │
  └─────────────────────────────┴──────────────┴──────────┘

  🔴 Bottleneck: generate_answer (97.1% of total)
     → LLM generation dominates — expected on local GPU
     → Use streaming to improve user experience
     → Consider: qwen3:4b for faster responses
```

---

## 🔑 Bridge to LangSmith (Phase 7)

LangSmith does exactly this but with:
- Web dashboard (not terminal table)
- Token counts and costs
- Side-by-side run comparisons
- Automatic run metadata (model name, temperature, etc.)

The `trace.to_dict()` output you build here is structurally identical to a LangSmith run record.

---

## ✅ Success Check

After running `example.py` you should see:
- Full trace table for a complete agent run
- Correct bottleneck identified (LLM generation)
- Recommendations shown based on timing thresholds
- Trace exportable as JSON dict
- Multiple runs compared side-by-side

---

## 🔗 Next Step

👉 [Milestone 6 — Full Single Agent](../milestone-6-full-single-agent/concept.md)
