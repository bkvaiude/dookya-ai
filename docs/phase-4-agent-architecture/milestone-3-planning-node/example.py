"""
Milestone 3 — Planning Node
==============================
GOAL: Build a PlannerNode that writes a JSON execution plan before any tools run.
      Simple queries take a fast path (no LLM). Complex = LLM writes the plan.

Lessons applied:
  ✓ StepTimer on every step
  ✓ Fast path for single-step queries (don't call LLM for simple cases)
  ✓ format="json" + temperature=0 for planner LLM call
  ✓ Plan validation before execution

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-4-agent-architecture/milestone-3-planning-node/example.py
"""

import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, field
from typing import Optional, Any
import ollama

from shared.timer import StepTimer
from shared.constants import (
    LLM_MODEL, ROUTER_TEMPERATURE, IntentType, normalize_bike
)


# ── Types ─────────────────────────────────────────────────────────────────────

@dataclass
class Intent:
    type             : str
    bikes            : list[str]       = field(default_factory=list)
    use_case         : Optional[str]   = None
    sentiment        : Optional[str]   = None
    aspect           : Optional[str]   = None
    max_price_lakh   : Optional[float] = None
    category         : Optional[str]   = None
    needs_multi_step : bool            = False
    confidence       : float           = 1.0


@dataclass
class PlanStep:
    step_id    : int
    tool       : str
    args       : dict
    depends_on : list[int]  = field(default_factory=list)
    purpose    : str        = ""


# ── Available tools catalog (planner must know these) ─────────────────────────
TOOL_CATALOG = {
    "search_reviews": {
        "description": "Retrieve owner review chunks for a bike from Qdrant",
        "args": "bike_name (required), use_case (optional), sentiment (optional)",
    },
    "compare_bikes": {
        "description": "Get specs + reviews for two bikes side by side",
        "args": "bike_a (required), bike_b (required), aspect (optional)",
    },
    "search_products": {
        "description": "Filter product catalog by budget / category",
        "args": "category (optional), max_price_lakh (optional), use_case (optional)",
    },
    "generate_answer": {
        "description": "Final step: generate natural language answer from tool results",
        "args": "question (auto-filled), context (auto-filled from previous steps)",
    },
}

TOOL_CATALOG_TEXT = "\n".join(
    f"  - {name}: {info['description']} | Args: {info['args']}"
    for name, info in TOOL_CATALOG.items()
)


# ── Fast-path plan builder (no LLM needed for simple queries) ─────────────────

def fast_plan(intent: Intent) -> list[PlanStep]:
    """
    For single-step intents, build the plan deterministically — no LLM call.
    Much faster: ~0ms vs ~1500ms for LLM.
    """
    if intent.type == IntentType.REVIEW_SEARCH:
        bike = intent.bikes[0] if intent.bikes else "unknown"
        return [PlanStep(1, "search_reviews",
                         {"bike_name": bike, "use_case": intent.use_case,
                          "sentiment": intent.sentiment},
                         purpose=f"Retrieve reviews for {bike}")]

    elif intent.type == IntentType.COMPARISON:
        return [PlanStep(1, "compare_bikes",
                         {"bike_a": intent.bikes[0], "bike_b": intent.bikes[1],
                          "aspect": intent.aspect},
                         purpose=f"Compare {intent.bikes[0]} vs {intent.bikes[1]}")]

    elif intent.type == IntentType.RECOMMENDATION:
        return [PlanStep(1, "search_products",
                         {"category": intent.category, "max_price_lakh": intent.max_price_lakh,
                          "use_case": intent.use_case},
                         purpose="Find matching bikes in catalog")]

    else:
        # Fallback: review search
        bike = intent.bikes[0] if intent.bikes else "unknown"
        return [PlanStep(1, "search_reviews", {"bike_name": bike},
                         purpose="Default: retrieve reviews")]


# ── LLM-based plan builder (for multi-step queries) ───────────────────────────

PLANNER_PROMPT = """You are a planning agent for a bike AI assistant.
Given the classified intent, write a detailed step-by-step execution plan.

INTENT:
{intent_json}

AVAILABLE TOOLS:
{tools}

Write a plan as a JSON array. Each step must have:
- step: integer (1-indexed)
- tool: one of the available tool names
- args: dict of arguments for the tool
- depends_on: list of step numbers this step must wait for (empty if no deps)
- purpose: one-line explanation of this step

RULES:
1. Always end with a generate_answer step
2. Steps with depends_on must come AFTER their dependencies
3. Independent steps can run in any order (parallel later)
4. Only use bike names exactly as given in the intent
5. Be minimal — no unnecessary steps

Output ONLY the JSON array:"""


def llm_plan(intent: Intent) -> list[PlanStep]:
    """Ask the LLM to write an execution plan for complex multi-step queries."""
    intent_dict = {
        "type"            : intent.type,
        "bikes"           : intent.bikes,
        "use_case"        : intent.use_case,
        "sentiment"       : intent.sentiment,
        "aspect"          : intent.aspect,
        "max_price_lakh"  : intent.max_price_lakh,
        "needs_multi_step": intent.needs_multi_step,
    }

    prompt = PLANNER_PROMPT.format(
        intent_json=json.dumps(intent_dict, indent=2),
        tools=TOOL_CATALOG_TEXT,
    )

    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": ROUTER_TEMPERATURE},
    )

    raw = resp["message"]["content"]
    try:
        plan_data = json.loads(raw)
        # Handle if LLM wraps in {"plan": [...]}
        if isinstance(plan_data, dict):
            plan_data = plan_data.get("plan", plan_data.get("steps", []))

        return [
            PlanStep(
                step_id=p.get("step", i+1),
                tool=p.get("tool", "search_reviews"),
                args=p.get("args", {}),
                depends_on=p.get("depends_on", []),
                purpose=p.get("purpose", ""),
            )
            for i, p in enumerate(plan_data)
        ]
    except (json.JSONDecodeError, AttributeError):
        # Fallback to fast_plan on parse error
        print("  ⚠️  LLM plan parse failed — using fast_plan fallback")
        return fast_plan(intent)


# ── Plan Validation ───────────────────────────────────────────────────────────

def validate_plan(plan: list[PlanStep]) -> list[str]:
    """Returns list of validation errors. Empty = plan is valid."""
    errors = []
    step_ids = {s.step_id for s in plan}

    if not plan:
        return ["Plan is empty"]

    for step in plan:
        for dep in step.depends_on:
            if dep not in step_ids:
                errors.append(f"Step {step.step_id} depends on unknown step {dep}")
        if step.tool not in TOOL_CATALOG:
            errors.append(f"Step {step.step_id}: unknown tool '{step.tool}'")

    return errors


# ── PlannerNode ───────────────────────────────────────────────────────────────

def planner_node(intent: Intent) -> tuple[list[PlanStep], dict]:
    """
    Takes an Intent, returns (plan, timing_info).
    Uses fast_plan for simple intents (no LLM), llm_plan for multi-step.
    """
    timer = StepTimer("planner_node")
    path_used = "fast"

    if intent.needs_multi_step or intent.type == IntentType.MULTI_STEP:
        # Complex query — LLM writes the plan
        with timer.step("llm_generate_plan", model=LLM_MODEL):
            path_used = "llm"
            plan = llm_plan(intent)
    else:
        # Simple query — deterministic fast path
        with timer.step("fast_plan_build"):
            plan = fast_plan(intent)

    with timer.step("validate_plan"):
        errors = validate_plan(plan)
        if errors:
            print(f"  ⚠️  Plan validation errors: {errors}")

    return plan, {"path": path_used, "steps": len(plan), "valid": not errors,
                  "timer": timer}


# ── Display ───────────────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_plan(plan: list[PlanStep], path: str):
    print(f"  Plan generated via: {'🚀 fast path (no LLM)' if path=='fast' else '🤖 LLM planner'}")
    print(f"  Steps ({len(plan)}):")
    for step in plan:
        deps = f" [after steps: {step.depends_on}]" if step.depends_on else ""
        print(f"    Step {step.step_id}: {step.tool}({step.args}){deps}")
        if step.purpose:
            print(f"             → {step.purpose}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    test_cases = [
        # (intent, description)
        (
            Intent(IntentType.REVIEW_SEARCH, bikes=[normalize_bike("Hunter 350")],
                   sentiment="negative", needs_multi_step=False),
            "Simple review search — fast path expected",
        ),
        (
            Intent(IntentType.COMPARISON,
                   bikes=[normalize_bike("R15"), normalize_bike("Apache RTR 310")],
                   aspect="performance", needs_multi_step=False),
            "Simple comparison — fast path expected",
        ),
        (
            Intent(IntentType.RECOMMENDATION, category="sports",
                   max_price_lakh=2.0, use_case="city", needs_multi_step=False),
            "Simple recommendation — fast path expected",
        ),
        (
            Intent(IntentType.MULTI_STEP,
                   bikes=[normalize_bike("R15"), normalize_bike("Apache RTR 310")],
                   use_case="city", needs_multi_step=True),
            "Multi-step: compare then recommend — LLM planner expected",
        ),
    ]

    fast_times = []
    llm_times  = []

    for intent, description in test_cases:
        sep(f"{description}")
        print(f"  Intent: {intent.type} | Multi-step: {intent.needs_multi_step}")
        print(f"  Bikes : {intent.bikes}\n")

        plan, meta = planner_node(intent)
        meta["timer"].report()

        print()
        print_plan(plan, meta["path"])

        total = meta["timer"].total_ms()
        if meta["path"] == "fast":
            fast_times.append(total)
        else:
            llm_times.append(total)

    # ── Timing comparison ─────────────────────────────────────────────────────
    sep("⚡ FAST PATH vs LLM PLANNER — Timing Comparison")
    if fast_times:
        print(f"\n  Fast path (no LLM): avg {sum(fast_times)/len(fast_times):.0f}ms")
    if llm_times:
        print(f"  LLM planner       : avg {sum(llm_times)/len(llm_times):.0f}ms")
    if fast_times and llm_times:
        ratio = (sum(llm_times)/len(llm_times)) / (sum(fast_times)/len(fast_times))
        print(f"  LLM is {ratio:.0f}x slower — use fast path whenever possible!")

    sep("✅ SUCCESS CHECK")
    print("""
  ✓ Simple queries use fast path (0ms LLM overhead)
  ✓ Multi-step queries use LLM planner with format="json"
  ✓ Each step has: tool, args, depends_on, purpose
  ✓ Plan validation catches bad step dependencies
  ✓ StepTimer shows fast_plan vs llm_generate_plan timing
  ✓ Plans stored and ready for ExecutionNode

  → Ready for Milestone 4: Multi-Step Execution!
""")


if __name__ == "__main__":
    main()
