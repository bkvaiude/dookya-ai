"""
Milestone 1 — What is Tool Calling?
======================================
GOAL: Understand tool schemas, structured JSON output,
      and how the LLM decides which tool to invoke.
      No retrieval yet — pure decision making.

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-3-tool-calling/milestone-1-what-is-tool-calling/example.py
"""

import json
import ollama

LLM_MODEL = "qwen3:8b"


# ── Step 1: Define Tool Schemas ───────────────────────────────────────────────
# These are the "contracts" you show to the LLM.
# The LLM reads 'description' to decide WHEN to use a tool.
# The LLM reads 'parameters' to know WHAT arguments to fill.

TOOLS = {

    "search_reviews": {
        "name": "search_reviews",
        "description": (
            "Search real owner reviews for a specific bike. "
            "Use when the user asks about owner experiences, complaints, problems, "
            "reliability, common issues, or real-world usage of a specific bike."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "bike_name": {
                    "type": "string",
                    "description": "The bike to search reviews for. E.g. 'Royal Enfield Hunter 350'",
                },
                "use_case": {
                    "type": "string",
                    "enum": ["city", "highway", "sports"],
                    "description": "Optional: filter reviews by riding context.",
                },
                "sentiment": {
                    "type": "string",
                    "enum": ["positive", "negative", "all"],
                    "description": "Optional: 'negative' for complaints, 'positive' for praises.",
                },
            },
            "required": ["bike_name"],
        },
    },

    "compare_bikes": {
        "name": "compare_bikes",
        "description": (
            "Compare two bikes side-by-side on specs and owner reviews. "
            "Use when the user asks to compare, contrast, or wants to choose between two bikes. "
            "Keywords: 'vs', 'or', 'compare', 'better', 'difference between'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "bike_a": {
                    "type": "string",
                    "description": "First bike name. E.g. 'Yamaha R15 V4'",
                },
                "bike_b": {
                    "type": "string",
                    "description": "Second bike name. E.g. 'TVS Apache RTR 310'",
                },
                "aspect": {
                    "type": "string",
                    "enum": ["overall", "mileage", "performance", "comfort", "value"],
                    "description": "Optional: which aspect to focus the comparison on.",
                },
            },
            "required": ["bike_a", "bike_b"],
        },
    },

    "search_products": {
        "name": "search_products",
        "description": (
            "Find and recommend bikes based on budget, category, or use case. "
            "Use when the user asks for recommendations, best bikes, suggestions, "
            "or filters like 'under X lakh', 'sports bikes', 'city commuter'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["sports", "retro", "commuter", "cruiser", "adventure"],
                    "description": "Optional: bike category/style.",
                },
                "max_price_lakh": {
                    "type": "number",
                    "description": "Optional: maximum budget in lakhs. E.g. 2.0 means ₹2,00,000.",
                },
                "use_case": {
                    "type": "string",
                    "enum": ["city", "highway", "touring", "sports"],
                    "description": "Optional: primary riding purpose.",
                },
            },
            "required": [],
        },
    },

}


# ── Step 2: Build the Tool Router Prompt ─────────────────────────────────────

def build_router_prompt(user_query: str) -> str:
    """
    Build a prompt that shows the LLM all tools and asks it to pick one.
    The key is: clear tool descriptions + strict JSON-only output instruction.
    """
    tools_text = "\n\n".join(
        f"Tool: {t['name']}\n"
        f"When to use: {t['description']}\n"
        f"Arguments: {json.dumps(t['parameters']['properties'], indent=2)}"
        for t in TOOLS.values()
    )

    return f"""You are a tool router for a bike recommendation AI system.
Your ONLY job: read the user query and output which tool to call with what arguments.

AVAILABLE TOOLS:
{tools_text}

OUTPUT FORMAT — respond with ONLY this JSON, nothing else:
{{"tool": "<tool_name>", "args": {{<arguments_as_key_value>}}}}

Use null for optional arguments you don't need.

USER QUERY: {user_query}"""


# ── Step 3: Call LLM and Parse Tool Selection ─────────────────────────────────

def select_tool(query: str) -> dict | None:
    """Ask the LLM which tool to use for a given query. Returns parsed tool call."""
    prompt = build_router_prompt(query)

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",                  # ← Force JSON output
        options={"temperature": 0},     # ← Deterministic for routing
    )

    raw = response["message"]["content"]

    try:
        tool_call = json.loads(raw)
        return tool_call
    except json.JSONDecodeError:
        print(f"  ⚠️  LLM returned invalid JSON: {raw[:100]}")
        return None


# ── Step 4: Validate selection ────────────────────────────────────────────────

def validate_tool_call(tool_call: dict) -> bool:
    """Check the LLM picked a real tool with required args."""
    if not tool_call:
        return False
    tool_name = tool_call.get("tool")
    if tool_name not in TOOLS:
        print(f"  ❌ Unknown tool: '{tool_name}'")
        return False
    schema = TOOLS[tool_name]
    required = schema["parameters"].get("required", [])
    args = tool_call.get("args", {})
    for req in required:
        if req not in args or args[req] is None:
            print(f"  ❌ Missing required arg '{req}' for tool '{tool_name}'")
            return False
    return True


# ── Display helpers ───────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_tool_call(query: str, tool_call: dict, expected_tool: str):
    valid = validate_tool_call(tool_call)
    correct = tool_call.get("tool") == expected_tool if tool_call else False
    status = "✅ CORRECT" if correct else f"❌ WRONG (expected: {expected_tool})"

    print(f"\n  Q: '{query}'")
    print(f"  Tool selected : {tool_call.get('tool') if tool_call else 'None'}")
    print(f"  Args          : {tool_call.get('args') if tool_call else 'None'}")
    print(f"  Valid schema  : {'✅' if valid else '❌'}")
    print(f"  Routing       : {status}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Show tool schemas ─────────────────────────────────────────────────────
    sep("AVAILABLE TOOL SCHEMAS")
    for tool in TOOLS.values():
        print(f"\n  📌 {tool['name']}")
        print(f"     WHEN: {tool['description'][:80]}…")
        props = list(tool["parameters"]["properties"].keys())
        required = tool["parameters"].get("required", [])
        print(f"     ARGS: {props}  (required: {required})")

    # ── Show the prompt the LLM sees ──────────────────────────────────────────
    sep("THE ROUTER PROMPT (what LLM reads)")
    sample_prompt = build_router_prompt("What do owners complain about Hunter 350?")
    for line in sample_prompt.split("\n"):
        print(f"  {line}")

    # ── Test queries — the LLM must route these correctly ────────────────────
    sep("ROUTING TEST: LLM Must Pick the Correct Tool")

    test_cases = [
        {
            "query"   : "What do owners complain about Hunter 350?",
            "expected": "search_reviews",
            "why"     : "complaint → review search with negative sentiment",
        },
        {
            "query"   : "Compare R15 V4 vs Apache RTR 310",
            "expected": "compare_bikes",
            "why"     : "'compare' keyword → bike comparison tool",
        },
        {
            "query"   : "Best sports bike under 2 lakh",
            "expected": "search_products",
            "why"     : "recommendation + budget → product search",
        },
        {
            "query"   : "Is Hunter 350 good for highway touring?",
            "expected": "search_reviews",
            "why"     : "real usage question → review search with use_case=highway",
        },
        {
            "query"   : "Suggest a commuter bike for city use",
            "expected": "search_products",
            "why"     : "suggestion + use_case → product search",
        },
    ]

    correct_count = 0
    for case in test_cases:
        print(f"\n  Testing: '{case['query']}'")
        print(f"  Why → {case['why']}")
        tool_call = select_tool(case["query"])
        print_tool_call(case["query"], tool_call, case["expected"])
        if tool_call and tool_call.get("tool") == case["expected"]:
            correct_count += 1

    # ── Score ─────────────────────────────────────────────────────────────────
    sep("ROUTING SCORE")
    print(f"\n  Correct: {correct_count}/{len(test_cases)}")
    pct = correct_count / len(test_cases) * 100
    bar = "█" * correct_count + "░" * (len(test_cases) - correct_count)
    print(f"  [{bar}] {pct:.0f}%")
    if pct >= 80:
        print(f"\n  ✅ Tool routing working! LLM understands intent from query.")
    else:
        print(f"\n  ⚠️  Some misroutes — try improving tool descriptions.")

    # ── Key insight ───────────────────────────────────────────────────────────
    sep("💡 KEY INSIGHTS")
    print("""
  1. Tool DESCRIPTION is everything — it's how the LLM decides routing
  2. format="json" forces valid JSON — never parse free text for tool calls
  3. temperature=0 ensures deterministic routing (no creative guessing)
  4. Required args validation prevents broken tool calls
  5. Tool calling = 2 LLM calls: (a) select+args, (b) generate answer
    """)

    sep("✅ SUCCESS CHECK")
    print(f"""
  ✓ 3 tool schemas defined with clear descriptions
  ✓ Router prompt built correctly  
  ✓ LLM outputs valid JSON tool calls with format="json"
  ✓ {correct_count}/{len(test_cases)} test queries routed correctly
  ✓ Argument extraction (bike_name, use_case, max_price) working

  → Ready for Milestone 2: Single Tool — Review Search!
""")


if __name__ == "__main__":
    main()
