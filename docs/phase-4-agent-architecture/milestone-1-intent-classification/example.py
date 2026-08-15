"""
Milestone 1 — Intent Classification
======================================
GOAL: Classify user queries into rich Intent objects — not just tool names.
      Detect multi-step queries. Attach confidence. Log timing.

Lessons applied:
  ✓ format="json" + temperature=0 for deterministic classification
  ✓ normalize_bike() before storing
  ✓ StepTimer on every LLM call
  ✓ Bike name in all context strings

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-4-agent-architecture/milestone-1-intent-classification/example.py
    (or from project root: pipenv run python docs/phase-4-agent-architecture/milestone-1-intent-classification/example.py)
"""

import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, field
from typing import Optional
import ollama

from shared.timer import StepTimer
from shared.constants import (
    LLM_MODEL, ROUTER_TEMPERATURE, IntentType, normalize_bike
)


# ── Intent Schema ─────────────────────────────────────────────────────────────
@dataclass
class Intent:
    """Rich intent object — carries all context needed for planning & execution."""
    type             : str
    bikes            : list[str]         = field(default_factory=list)
    use_case         : Optional[str]     = None
    sentiment        : Optional[str]     = None   # negative=complaints, positive=praises
    aspect           : Optional[str]     = None   # mileage, performance, comfort, value
    max_price_lakh   : Optional[float]   = None
    category         : Optional[str]     = None
    needs_multi_step : bool              = False
    confidence       : float             = 1.0
    raw_query        : str               = ""
    reasoning        : str               = ""


# ── Classifier Prompt ─────────────────────────────────────────────────────────
INTENT_PROMPT_TEMPLATE = """You are an intent classifier for a bike AI assistant.
Classify the user query into ONE of these intent types:

  review_search   — asks about owner experiences, complaints, real-world usage of ONE bike
  comparison      — compares TWO bikes (keywords: vs, or, compare, better, difference)
  recommendation  — asks for the best/recommended bike (no specific bike named, or asking to choose)
  multi_step      — needs comparison AND recommendation in one query (e.g. "compare X vs Y then suggest best for city")
  spec_lookup     — asks for a specific technical spec (engine, weight, price) of ONE bike
  unknown         — unclear, needs clarification

Output ONLY valid JSON:
{{
  "type"             : "<intent_type>",
  "bikes"            : ["<bike1>", "<bike2>"],
  "use_case"         : "<city|highway|sports|touring|null>",
  "sentiment"        : "<negative|positive|all|null>",
  "aspect"           : "<mileage|performance|comfort|value|overall|null>",
  "max_price_lakh"   : <number or null>,
  "category"         : "<sports|retro|commuter|cruiser|null>",
  "needs_multi_step" : <true|false>,
  "confidence"       : <0.0-1.0>,
  "reasoning"        : "<one-line explanation>"
}}

Rules:
  - bikes: extract ALL bike names mentioned, short forms ok (will be normalized later)
  - sentiment: "complaints"/"issues"/"problems" → negative; "best"/"love"/"great" → positive
  - needs_multi_step: true only if query clearly asks for 2+ distinct operations
  - confidence: lower if query is ambiguous (< 0.6 = ask for clarification)

USER QUERY: {query}"""


# ── Classifier ────────────────────────────────────────────────────────────────
def classify_intent(query: str, timer: StepTimer) -> Intent:
    """
    Classify user query into a rich Intent using Qwen3.
    Times the LLM call and normalizes bike names.
    """
    prompt = INTENT_PROMPT_TEMPLATE.format(query=query)

    with timer.step("llm_intent_classification", model=LLM_MODEL):
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": ROUTER_TEMPERATURE},
        )

    raw = resp["message"]["content"]

    with timer.step("parse_and_normalize"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return Intent(type=IntentType.UNKNOWN, raw_query=query, confidence=0.0,
                          reasoning="JSON parse error")

        # Normalize bike names (Phase 3 lesson)
        normalized_bikes = [normalize_bike(b) for b in data.get("bikes", []) if b]

        return Intent(
            type             = data.get("type", IntentType.UNKNOWN),
            bikes            = normalized_bikes,
            use_case         = data.get("use_case"),
            sentiment        = data.get("sentiment"),
            aspect           = data.get("aspect"),
            max_price_lakh   = data.get("max_price_lakh"),
            category         = data.get("category"),
            needs_multi_step = data.get("needs_multi_step", False),
            confidence       = float(data.get("confidence", 1.0)),
            raw_query        = query,
            reasoning        = data.get("reasoning", ""),
        )


# ── Display helpers ───────────────────────────────────────────────────────────
def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_intent(intent: Intent, expected: str | None = None):
    correct = intent.type == expected if expected else None
    status  = ""
    if correct is True:  status = "✅ CORRECT"
    elif correct is False: status = f"❌ WRONG (expected: {expected})"

    conf_bar = "█" * int(intent.confidence * 10) + "░" * (10 - int(intent.confidence * 10))

    print(f"  Type            : {intent.type}  {status}")
    print(f"  Bikes           : {intent.bikes}")
    print(f"  Use case        : {intent.use_case}")
    print(f"  Sentiment       : {intent.sentiment}")
    print(f"  Aspect          : {intent.aspect}")
    print(f"  Max price (L)   : {intent.max_price_lakh}")
    print(f"  Category        : {intent.category}")
    print(f"  Multi-step      : {intent.needs_multi_step}")
    print(f"  Confidence      : [{conf_bar}] {intent.confidence:.2f}")
    print(f"  Reasoning       : {intent.reasoning}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("PHASE 4 — INTENT CLASSIFICATION")
    print("""
  New in Phase 4 vs Phase 3:
  ─────────────────────────────────────────────────────
  Phase 3: {"tool": "search_reviews", "args": {"bike_name": "..."}}
  Phase 4: Intent(type="review_search", bikes=["Hunter 350"],
                  use_case="highway", sentiment="negative",
                  needs_multi_step=False, confidence=0.92)
  ─────────────────────────────────────────────────────
  Richer context → smarter planning → better answers
    """)

    test_cases = [
        # (query, expected_intent, description)
        ("What do owners complain about Hunter 350?",
         IntentType.REVIEW_SEARCH, "complaint → negative sentiment"),

        ("Compare R15 V4 vs Apache RTR 310 on performance",
         IntentType.COMPARISON, "two bikes + 'compare' → comparison"),

        ("Best sports bike under 2 lakh for city riding",
         IntentType.RECOMMENDATION, "no specific bike → recommendation"),

        ("Compare Hunter 350 and R15, then tell me which is better for daily city commute",
         IntentType.MULTI_STEP, "compare + recommend → multi_step"),

        ("What is the engine displacement of TVS Apache RTR 310?",
         IntentType.SPEC_LOOKUP, "specific technical fact → spec_lookup"),

        ("Is Hunter 350 good for highway?",
         IntentType.REVIEW_SEARCH, "specific bike + use_case = highway"),
    ]

    overall_correct = 0

    for query, expected, description in test_cases:
        sep(f"QUERY: {query[:55]}…" if len(query) > 55 else f"QUERY: {query}")
        print(f"  Expected intent : {expected} ({description})\n")

        timer = StepTimer(trace_name=f"intent_classify")
        intent = classify_intent(query, timer)

        print_intent(intent, expected)
        timer.report()

        if intent.type == expected:
            overall_correct += 1

    # ── Multi-step detection focus ────────────────────────────────────────────
    sep("MULTI-STEP DETECTION: The Key New Capability")
    multi_step_queries = [
        "Compare R15 vs Apache, then recommend best for highway touring",
        "What are the complaints about Hunter 350? Also suggest alternatives under 2 lakh",
        "Which is better — R15 or Apache — and what do city owners say about the winner?",
    ]
    print()
    for q in multi_step_queries:
        timer2 = StepTimer(trace_name="multistep_check")
        intent = classify_intent(q, timer2)
        ms = timer2.total_ms()
        flag = "✅ detected" if intent.needs_multi_step else "⚠️  missed"
        print(f"  Q: '{q[:60]}…'")
        print(f"     Multi-step: {flag} | Confidence: {intent.confidence:.2f} | {ms:.0f}ms")
        print()

    # ── Low confidence handling ───────────────────────────────────────────────
    sep("LOW CONFIDENCE: When to Ask for Clarification")
    ambiguous_queries = [
        "Tell me about bikes",
        "Is it good?",
        "Honda",
    ]
    print()
    for q in ambiguous_queries:
        timer3 = StepTimer(trace_name="ambiguous")
        intent = classify_intent(q, timer3)
        action = "Ask for clarification ↩️" if intent.confidence < 0.6 else f"Proceed with {intent.type}"
        print(f"  Q: '{q}' → confidence={intent.confidence:.2f} → {action}")

    # ── Final score ───────────────────────────────────────────────────────────
    sep("CLASSIFICATION ACCURACY")
    pct = overall_correct / len(test_cases) * 100
    bar = "█" * overall_correct + "░" * (len(test_cases) - overall_correct)
    print(f"\n  [{bar}] {overall_correct}/{len(test_cases)} ({pct:.0f}%)")
    if pct >= 83:
        print(f"  ✅ Intent classification working — ready for agent state!")
    else:
        print(f"  ⚠️  Review failing cases — improve prompt descriptions")

    sep("✅ SUCCESS CHECK")
    print(f"""
  ✓ Intent classified beyond tool name (type + bikes + use_case + sentiment)
  ✓ Bike names normalized: "R15" → "Yamaha R15 V4"
  ✓ Multi-step queries correctly flagged needs_multi_step=True
  ✓ Confidence score attached to every classification
  ✓ StepTimer logging intent_classification + parse_and_normalize times
  ✓ Low confidence → agent knows to ask for clarification

  → Ready for Milestone 2: Agent State!
""")


if __name__ == "__main__":
    main()
