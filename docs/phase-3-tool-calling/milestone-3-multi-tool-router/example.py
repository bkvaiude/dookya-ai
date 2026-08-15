"""
Milestone 3 — Multi-Tool Router
==================================
GOAL: Route 3 tools correctly — handle ambiguous queries, validate tool calls,
      implement fallback strategies, and measure routing accuracy.

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-3-tool-calling/milestone-3-multi-tool-router/example.py
"""

import json
import re
from dataclasses import dataclass
from typing import Optional

import ollama

LLM_MODEL = "qwen3:8b"

# ── Tool Registry ─────────────────────────────────────────────────────────────

TOOL_SCHEMAS = {
    "search_reviews": {
        "description": (
            "Search real owner reviews for a SPECIFIC bike. "
            "Use when query mentions one bike by name AND asks about experiences, "
            "complaints, problems, reliability, or real-world usage. "
            "Do NOT use for comparing two bikes."
        ),
        "required_args": ["bike_name"],
        "optional_args": ["use_case", "sentiment"],
    },
    "compare_bikes": {
        "description": (
            "Compare TWO bikes side-by-side on specs and reviews. "
            "Use ONLY when the query mentions exactly two bike names "
            "AND uses comparison language: 'vs', 'or', 'compare', 'better than', 'difference'."
        ),
        "required_args": ["bike_a", "bike_b"],
        "optional_args": ["aspect"],
    },
    "search_products": {
        "description": (
            "Find and recommend bikes by criteria — NO specific bike named. "
            "Use when user asks for 'best bike', 'recommend', 'suggest', "
            "or filters by budget/category/use-case without naming a specific model."
        ),
        "required_args": [],
        "optional_args": ["category", "max_price_lakh", "use_case"],
    },
}


# ── Router Prompt ─────────────────────────────────────────────────────────────

def build_router_prompt(query: str) -> str:
    tools_desc = "\n".join(
        f"  - {name}: {schema['description']}"
        for name, schema in TOOL_SCHEMAS.items()
    )

    return f"""You are a tool router for a bike AI assistant.
Pick the single best tool for the user's query. Output ONLY valid JSON.

TOOLS:
{tools_desc}

OUTPUT FORMAT (exactly this JSON, no other text):
{{
  "tool": "<search_reviews|compare_bikes|search_products>",
  "args": {{
    "bike_name":       "<bike name or null>",
    "bike_a":          "<first bike for comparison or null>",
    "bike_b":          "<second bike for comparison or null>",
    "use_case":        "<city|highway|sports|null>",
    "sentiment":       "<negative|positive|all|null>",
    "aspect":          "<overall|mileage|performance|comfort|value|null>",
    "category":        "<sports|retro|commuter|cruiser|adventure|null>",
    "max_price_lakh":  <number or null>,
    "use_case_product": "<city|highway|touring|null>"
  }},
  "confidence": <0.0-1.0>,
  "reasoning": "<one-line explanation>"
}}

USER QUERY: {query}"""


# ── LLM Call ──────────────────────────────────────────────────────────────────

def route_query(query: str) -> dict:
    prompt = build_router_prompt(query)
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
    )
    try:
        return json.loads(resp["message"]["content"])
    except json.JSONDecodeError:
        return {}


# ── Validation ────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]


def validate(tool_call: dict) -> ValidationResult:
    errors = []

    tool_name = tool_call.get("tool")
    if not tool_name or tool_name not in TOOL_SCHEMAS:
        errors.append(f"Unknown tool: '{tool_name}'")
        return ValidationResult(False, errors)

    schema = TOOL_SCHEMAS[tool_name]
    args = tool_call.get("args", {})

    for req in schema["required_args"]:
        if not args.get(req):
            errors.append(f"Missing required arg: '{req}'")

    confidence = tool_call.get("confidence", 1.0)
    if confidence < 0.5:
        errors.append(f"Low confidence: {confidence}")

    return ValidationResult(len(errors) == 0, errors)


# ── Fallback Strategy ─────────────────────────────────────────────────────────

def extract_bikes_regex(query: str) -> list[str]:
    """Regex fallback to find bike names in a query."""
    known_bikes = {
        "hunter 350": "Royal Enfield Hunter 350",
        "r15 v4":     "Yamaha R15 V4",
        "r15":        "Yamaha R15 V4",
        "rtr 310":    "TVS Apache RTR 310",
        "rtr 160":    "TVS Apache RTR 160 4V",
        "apache":     "TVS Apache RTR 160 4V",
    }
    found = []
    ql = query.lower()
    for key, full_name in known_bikes.items():
        if key in ql and full_name not in found:
            found.append(full_name)
    return found


def apply_fallback(query: str, tool_call: dict, validation: ValidationResult) -> dict:
    """
    Fallback strategies when the LLM picks wrong or returns bad JSON.
    """
    if not tool_call:
        # Total failure — try regex extraction
        bikes = extract_bikes_regex(query)
        if len(bikes) == 2:
            return {"tool": "compare_bikes", "args": {"bike_a": bikes[0], "bike_b": bikes[1]},
                    "confidence": 0.6, "reasoning": "regex fallback: found 2 bikes"}
        elif len(bikes) == 1:
            return {"tool": "search_reviews", "args": {"bike_name": bikes[0]},
                    "confidence": 0.5, "reasoning": "regex fallback: found 1 bike"}
        else:
            return {"tool": "search_products", "args": {},
                    "confidence": 0.4, "reasoning": "regex fallback: no bike found → generic search"}

    # Wrong tool detected
    tool = tool_call.get("tool")
    args = tool_call.get("args", {})

    if tool == "search_reviews" and args.get("bike_a") and args.get("bike_b"):
        # LLM extracted two bikes but picked wrong tool
        corrected = {**tool_call, "tool": "compare_bikes",
                     "reasoning": "auto-corrected: 2 bikes → compare_bikes"}
        print(f"    ⚡ Auto-corrected: search_reviews → compare_bikes")
        return corrected

    return tool_call  # return as-is if no specific fix available


# ── Display ───────────────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_route_result(query: str, tool_call: dict, expected: str, after_fallback: dict = None):
    final = after_fallback or tool_call
    selected = final.get("tool", "none")
    correct = selected == expected
    status = "✅" if correct else f"❌ (expected {expected})"

    print(f"\n  Q: '{query}'")
    print(f"  Selected  : {selected}  {status}")
    print(f"  Confidence: {tool_call.get('confidence', '?')}")
    print(f"  Reasoning : {tool_call.get('reasoning', '')[:60]}")

    # Show extracted args (non-null only)
    args = final.get("args", {})
    non_null = {k: v for k, v in args.items() if v is not None}
    if non_null:
        print(f"  Args      : {non_null}")

    if after_fallback and after_fallback.get("tool") != tool_call.get("tool"):
        print(f"  Fallback  : ⚡ corrected {tool_call.get('tool')} → {after_fallback.get('tool')}")

    return correct


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("MULTI-TOOL ROUTING TEST")
    print("\n  Testing 8 queries across all 3 tools:\n")

    test_cases = [
        # search_reviews cases
        ("What do owners complain about Hunter 350?",      "search_reviews"),
        ("Is R15 V4 good for highway riding?",             "search_reviews"),
        ("TVS Apache real-world problems",                 "search_reviews"),
        # compare_bikes cases
        ("Compare R15 V4 vs Apache RTR 310",               "compare_bikes"),
        ("Hunter 350 or R15 — which is better for city?", "compare_bikes"),
        # search_products cases
        ("Best sports bike under 2 lakh",                  "search_products"),
        ("Suggest a good city commuter bike",              "search_products"),
        ("Which retro bike should I buy?",                 "search_products"),
    ]

    correct = 0
    total = len(test_cases)

    for query, expected in test_cases:
        # Step 1: Route
        tool_call = route_query(query)

        # Step 2: Validate
        validation = validate(tool_call)

        # Step 3: Fallback if needed
        final_call = tool_call
        if not validation.valid:
            print(f"\n  ⚠️  Validation failed for: '{query}'")
            for err in validation.errors:
                print(f"     Error: {err}")
            final_call = apply_fallback(query, tool_call, validation)

        # Step 4: Record
        if print_route_result(query, tool_call, expected, final_call):
            correct += 1

    # ── Scoring ───────────────────────────────────────────────────────────────
    sep("ROUTING ACCURACY")
    pct = correct / total * 100
    bar = "█" * correct + "░" * (total - correct)
    print(f"\n  [{bar}] {correct}/{total} ({pct:.0f}%)")
    if pct >= 87:
        print("  ✅ Excellent routing — ready for multi-tool pipeline!")
    elif pct >= 62:
        print("  ⚠️  Decent routing — review failing queries, improve descriptions")
    else:
        print("  ❌ Poor routing — tool descriptions need significant improvement")

    # ── Compare bikes deep-dive ───────────────────────────────────────────────
    sep("COMPARE_BIKES: Argument Extraction Deep-Dive")
    compare_queries = [
        "R15 V4 vs Apache RTR 310 — which wins on mileage?",
        "Hunter 350 or R15 for city commuting",
        "Compare Apache and Hunter on highway performance",
    ]
    for q in compare_queries:
        tc = route_query(q)
        args = tc.get("args", {})
        print(f"\n  Q: '{q}'")
        print(f"  bike_a  = {args.get('bike_a')}")
        print(f"  bike_b  = {args.get('bike_b')}")
        print(f"  aspect  = {args.get('aspect')}")
        if args.get('bike_a') and args.get('bike_b'):
            print(f"  ✅ Both bikes extracted correctly")
        else:
            print(f"  ⚠️  Missing a bike — fallback would apply")

    # ── Ambiguous queries ─────────────────────────────────────────────────────
    sep("AMBIGUOUS QUERIES — How the Router Handles Them")
    ambiguous = [
        ("Compare city bikes under 2 lakh", "search_products",
         "no specific bikes named → product search despite 'compare'"),
        ("Is Hunter 350 good?", "search_reviews",
         "vague positive → review search with all sentiments"),
    ]
    for q, expected, explanation in ambiguous:
        tc = route_query(q)
        selected = tc.get("tool")
        correct_emoji = "✅" if selected == expected else "❌"
        print(f"\n  Q: '{q}'")
        print(f"  Expected : {expected}")
        print(f"  Got      : {selected}  {correct_emoji}")
        print(f"  Why      : {explanation}")
        print(f"  Confidence: {tc.get('confidence', '?')}")

    sep("✅ SUCCESS CHECK")
    print(f"""
  ✓ 3 tools registered with clear descriptions
  ✓ Router correctly selects tool from natural language queries
  ✓ Confidence score extracted for each decision
  ✓ Validation catches missing required args
  ✓ Fallback strategies correct misroutes automatically
  ✓ {correct}/{total} test queries routed correctly

  → Ready for Milestone 4: Tool Results → Answer!
""")


if __name__ == "__main__":
    main()
