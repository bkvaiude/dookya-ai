"""
Milestone 4 — Tool Results → Answer (Call 2)
===============================================
GOAL: Take structured tool output and generate a clear, grounded natural
      language answer. Each tool type needs its own answer prompt.

This is the "observation → response" step that most tutorials skip.

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-3-tool-calling/milestone-4-tool-results-to-answer/example.py
"""

import json
import ollama

LLM_MODEL = "qwen3:8b"


# ── Simulated Tool Results (what each tool would return) ──────────────────────
# These simulate the output of search_reviews(), compare_bikes(), search_products()

SEARCH_REVIEWS_RESULT = {
    "tool"    : "search_reviews",
    "query"   : "Is Hunter 350 good for highway touring?",
    "args"    : {"bike_name": "Royal Enfield Hunter 350", "use_case": "highway"},
    "chunks"  : [
        {"reviewer": "Ravi Kumar",  "rating": 2, "use_case": "highway",
         "text": "Disappointed with long-distance touring. At 90-100 kmph the engine struggles and vibrations get intense."},
        {"reviewer": "Ravi Kumar",  "rating": 2, "use_case": "highway",
         "text": "Fuel tank is small — you need to stop every 200km. The suspension is too soft for loaded touring with luggage."},
        {"reviewer": "Ravi Kumar",  "rating": 2, "use_case": "highway",
         "text": "Engine oil leak at 8000km. Dealer resolved it but took 10 days. Would not recommend for highway touring."},
        {"reviewer": "Arjun Mehta", "rating": 3, "use_case": "city",
         "text": "Significant vibrations above 80 kmph. The single-channel ABS feels inadequate during emergency braking."},
    ],
}

COMPARE_BIKES_RESULT = {
    "tool"   : "compare_bikes",
    "query"  : "Compare R15 V4 vs Apache RTR 310 for sports riding",
    "args"   : {"bike_a": "Yamaha R15 V4", "bike_b": "TVS Apache RTR 310", "aspect": "performance"},
    "bike_a" : {
        "name"    : "Yamaha R15 V4",
        "price"   : 181000,
        "engine"  : "155cc",
        "mileage" : "45 kmpl",
        "category": "sports",
        "features": ["VVA", "Traction Control", "Slipper Clutch", "Full Fairing"],
        "review_summary": "Owners love the VVA technology and sharp handling. Aggressive position not great for daily use.",
        "avg_rating": 4.5,
        "sample_reviews": [
            "Best 150cc sports bike in India — traction control at this price is unbelievable.",
            "VVA makes the power delivery smooth at low RPM and exciting at high RPM.",
        ],
    },
    "bike_b" : {
        "name"    : "TVS Apache RTR 310",
        "price"   : 243000,
        "engine"  : "312cc",
        "mileage" : "30 kmpl",
        "category": "sports",
        "features": ["Bi-directional QS", "Cornering ABS", "Ride-by-Wire", "TFT Display"],
        "review_summary": "Owners praise the bigger engine and track-ready performance. Expensive but worth it for enthusiasts.",
        "avg_rating": 4.3,
        "sample_reviews": [
            "312cc makes a massive difference on highways — the RTR 310 is a completely different league.",
            "Cornering ABS gives real confidence in twisties. Worth every rupee.",
        ],
    },
}

SEARCH_PRODUCTS_RESULT = {
    "tool"  : "search_products",
    "query" : "Best sports bike under 2 lakh",
    "args"  : {"category": "sports", "max_price_lakh": 2.0},
    "bikes" : [
        {
            "name"    : "Yamaha R15 V4",
            "price"   : 181000,
            "mileage" : "45 kmpl",
            "engine"  : "155cc",
            "features": ["VVA", "Traction Control", "Slipper Clutch"],
            "rating"  : 4.5,
            "best_for": "track days, sports commuting",
        },
        {
            "name"    : "TVS Apache RTR 160 4V",
            "price"   : 135000,
            "mileage" : "45 kmpl",
            "engine"  : "159cc",
            "features": ["Dual-Channel ABS", "Race-tuned Suspension"],
            "rating"  : 4.2,
            "best_for": "city sports, value for money",
        },
        {
            "name"    : "KTM Duke 200",
            "price"   : 192000,
            "mileage" : "35 kmpl",
            "engine"  : "199cc",
            "features": ["Naked sports", "WP Suspension", "Slipper Clutch"],
            "rating"  : 4.3,
            "best_for": "spirited city riding, nakeds",
        },
    ],
}


# ── Answer Prompt Builders (one per tool type) ─────────────────────────────────

def build_review_answer_prompt(result: dict) -> str:
    chunks = result["chunks"]
    context = "\n\n".join(
        f"[{c['reviewer']} — {'⭐'*c['rating']} — {c['use_case']}]\n{c['text']}"
        for c in chunks
    )
    return f"""You are a bike expert advisor (Dookya AI).
Answer the user's question ONLY using the owner reviews below.
Do not add information from outside the reviews.
Cite reviewer names to build credibility. Be concise (3-5 sentences or bullet points).

OWNER REVIEWS:
---
{context}
---

USER QUESTION: {result['query']}

ANSWER:"""


def build_comparison_answer_prompt(result: dict) -> str:
    a = result["bike_a"]
    b = result["bike_b"]

    def fmt_bike(bike: dict) -> str:
        return (
            f"Name    : {bike['name']}\n"
            f"Price   : ₹{bike['price']:,}\n"
            f"Engine  : {bike['engine']}\n"
            f"Mileage : {bike['mileage']}\n"
            f"Avg Rating: {bike['avg_rating']}/5\n"
            f"Features: {', '.join(bike['features'])}\n"
            f"Owner Summary: {bike['review_summary']}\n"
            f"Owner Quotes:\n" +
            "\n".join(f"  • {q}" for q in bike["sample_reviews"])
        )

    return f"""You are a bike comparison expert (Dookya AI).
Compare the two bikes based ONLY on the data provided below.
Use a structured format with clear sections. 
State which bike wins on the asked aspect and why.
Do not add specs not provided.

BIKE A — {a['name']}:
{fmt_bike(a)}

BIKE B — {b['name']}:
{fmt_bike(b)}

USER QUESTION: {result['query']}

COMPARISON (structured, clear, cite evidence from above):"""


def build_recommendation_answer_prompt(result: dict) -> str:
    bikes = result["bikes"]

    bikes_text = ""
    for i, bike in enumerate(bikes, 1):
        bikes_text += (
            f"\n{i}. {bike['name']}\n"
            f"   Price   : ₹{bike['price']:,}\n"
            f"   Mileage : {bike['mileage']}\n"
            f"   Engine  : {bike['engine']}\n"
            f"   Rating  : {bike['rating']}/5\n"
            f"   Features: {', '.join(bike['features'])}\n"
            f"   Best for: {bike['best_for']}\n"
        )

    return f"""You are a bike recommendation advisor (Dookya AI).
Recommend the best option(s) from the list below for the user's specific needs.
Rank them by fit, explain briefly why each suits (or doesn't suit) the requirement.
Only recommend bikes from the list — do not suggest unlisted bikes.

AVAILABLE BIKES:
{bikes_text}

USER REQUEST: {result['query']}

RECOMMENDATIONS (ranked by fit, with brief reasoning):"""


# ── Call 2: Generate answer from tool results ─────────────────────────────────

def generate_answer(prompt: str) -> str:
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.3},   # slightly creative but mostly factual
    )
    return resp["message"]["content"]


# ── Display ───────────────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_answer(label: str, query: str, answer: str):
    print(f"\n  Tool    : {label}")
    print(f"  Query   : '{query}'")
    print(f"\n  {'─'*60}")
    print(f"  ANSWER:")
    for line in answer.strip().split("\n"):
        print(f"  {line}")
    print(f"  {'─'*60}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Scenario 1: search_reviews ────────────────────────────────────────────
    sep("SCENARIO 1: search_reviews → Answer")
    prompt_1 = build_review_answer_prompt(SEARCH_REVIEWS_RESULT)
    print(f"\n  Answer prompt (first 300 chars):")
    print(f"  {prompt_1[:300]}…")
    print(f"\n  Generating answer…")
    answer_1 = generate_answer(prompt_1)
    print_answer("search_reviews", SEARCH_REVIEWS_RESULT["query"], answer_1)

    # Grounding check
    print(f"\n  GROUNDING CHECK:")
    reviewer_names = ["Ravi Kumar", "Arjun Mehta"]
    for name in reviewer_names:
        cited = name in answer_1
        print(f"    {'✅' if cited else '⚠️ '} '{name}' cited in answer: {cited}")

    # ── Scenario 2: compare_bikes ─────────────────────────────────────────────
    sep("SCENARIO 2: compare_bikes → Answer")
    prompt_2 = build_comparison_answer_prompt(COMPARE_BIKES_RESULT)
    print(f"\n  Generating comparison…")
    answer_2 = generate_answer(prompt_2)
    print_answer("compare_bikes", COMPARE_BIKES_RESULT["query"], answer_2)

    # Data reference check
    print(f"\n  DATA REFERENCE CHECK:")
    data_points = ["R15", "RTR 310", "155cc", "312cc", "181", "243"]
    for dp in data_points:
        found = dp in answer_2
        print(f"    {'✅' if found else '⚠️ '} '{dp}' referenced: {found}")

    # ── Scenario 3: search_products ───────────────────────────────────────────
    sep("SCENARIO 3: search_products → Recommendations")
    prompt_3 = build_recommendation_answer_prompt(SEARCH_PRODUCTS_RESULT)
    print(f"\n  Generating recommendations…")
    answer_3 = generate_answer(prompt_3)
    print_answer("search_products", SEARCH_PRODUCTS_RESULT["query"], answer_3)

    # Hallucination check — it should NOT mention bikes outside our list
    print(f"\n  HALLUCINATION CHECK:")
    unlisted_bikes = ["Duke 390", "Pulsar", "Gixxer", "CBR"]
    for bike in unlisted_bikes:
        if bike in answer_3:
            print(f"    ❌ HALLUCINATION: '{bike}' not in our product list but mentioned!")
    listed_bikes = [b["name"] for b in SEARCH_PRODUCTS_RESULT["bikes"]]
    for bike in listed_bikes:
        if bike.split()[0] in answer_3:
            print(f"    ✅ '{bike}' from product list correctly referenced")

    # ── Key lesson ────────────────────────────────────────────────────────────
    sep("💡 THE COMPLETE 2-CALL PATTERN")
    print("""
  CALL 1 — Tool Selection (fast, deterministic):
    Input : User query
    Output: {"tool": "...", "args": {...}}
    Model : temperature=0 (always same decision)

  TOOL EXECUTION (Python, no LLM):
    Input : tool_name + args
    Output: structured data (chunks / comparison dict / bike list)

  CALL 2 — Answer Generation (creative, grounded):
    Input : tool results + user question
    Output: Natural language answer
    Model : temperature=0.3 (slightly creative but factual)

  Each call has different temperature — routing needs determinism,
  answering needs some natural language creativity.
    """)

    sep("✅ SUCCESS CHECK")
    print("""
  ✓ 3 different answer prompt templates (one per tool type)
  ✓ Review answer cites specific reviewer names
  ✓ Comparison answer references actual specs (price, engine, mileage)
  ✓ Recommendation answer ranks from the provided list only
  ✓ No hallucinated facts outside provided tool results

  → Ready for Milestone 5: Full Tool-Calling Pipeline!
""")


if __name__ == "__main__":
    main()
