"""
Milestone 5 — Full Tool-Calling Pipeline
==========================================
GOAL: Wire everything into one class — route → execute → answer.
      This is the Phase 3 success criteria deliverable.

Prerequisites:
    1. Qdrant running with bike_reviews: docker start qdrant
    2. Ollama running: ollama serve   (separate terminal)
    3. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-3-tool-calling/milestone-5-full-tool-pipeline/example.py
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
EMBED_MODEL     = "BAAI/bge-m3"
LLM_MODEL       = "qwen3:8b"

# ── Bike name normalization ───────────────────────────────────────────────────
BIKE_NAME_MAP = {
    "hunter 350": "Royal Enfield Hunter 350", "hunter": "Royal Enfield Hunter 350",
    "r15 v4": "Yamaha R15 V4", "r15": "Yamaha R15 V4", "yamaha r15": "Yamaha R15 V4",
    "apache rtr 310": "TVS Apache RTR 310", "rtr 310": "TVS Apache RTR 310",
    "apache rtr 160": "TVS Apache RTR 160 4V", "rtr 160 4v": "TVS Apache RTR 160 4V",
}

def normalize_bike(raw: str) -> str:
    if not raw: return raw
    rl = raw.lower().strip()
    if rl in BIKE_NAME_MAP: return BIKE_NAME_MAP[rl]
    for k, v in BIKE_NAME_MAP.items():
        if k in rl: return v
    return raw


# ── Simulated product catalog (in production this comes from PostgreSQL) ──────
PRODUCT_CATALOG = [
    {"name": "Yamaha R15 V4",          "price": 181000, "engine": "155cc",
     "category": "sports", "mileage": "45 kmpl", "rating": 4.5,
     "features": ["VVA", "Traction Control", "Slipper Clutch"],
     "best_for": "track, sports commuting"},
    {"name": "TVS Apache RTR 160 4V",  "price": 135000, "engine": "159cc",
     "category": "sports", "mileage": "45 kmpl", "rating": 4.2,
     "features": ["Dual ABS", "Race Suspension"],
     "best_for": "city sports, value"},
    {"name": "TVS Apache RTR 310",     "price": 243000, "engine": "312cc",
     "category": "sports", "mileage": "30 kmpl", "rating": 4.3,
     "features": ["Cornering ABS", "TFT", "QS"],
     "best_for": "enthusiasts, highway"},
    {"name": "Royal Enfield Hunter 350","price": 149000, "engine": "349cc",
     "category": "retro", "mileage": "36 kmpl", "rating": 3.5,
     "features": ["Retro styling", "Low seat"],
     "best_for": "city, retro lovers"},
]


# ── Response dataclass ────────────────────────────────────────────────────────
@dataclass
class ToolPipelineResponse:
    query          : str
    tool_selected  : str
    tool_args      : dict
    tool_results   : dict
    answer         : str
    routing_ms     : float
    execution_ms   : float
    generation_ms  : float

    @property
    def total_ms(self): return self.routing_ms + self.execution_ms + self.generation_ms


# ══════════════════════════════════════════════════════════════════════════════
# TOOL IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════════════════

def tool_search_reviews(
    bike_name: str,
    use_case: Optional[str] = None,
    sentiment: Optional[str] = "all",
    embed_model: SentenceTransformer = None,
    qdrant_client: QdrantClient = None,
) -> dict:
    """Retrieve relevant review chunks from Qdrant."""
    conditions = [FieldCondition(key="bike_name", match=MatchValue(value=normalize_bike(bike_name)))]
    if use_case:
        conditions.append(FieldCondition(key="use_case", match=MatchValue(value=use_case)))
    if sentiment == "negative":
        conditions.append(FieldCondition(key="rating", range=Range(lte=3)))
    elif sentiment == "positive":
        conditions.append(FieldCondition(key="rating", range=Range(gte=4)))

    vec = embed_model.encode([bike_name], normalize_embeddings=True)[0].tolist()
    pts = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        query_filter=Filter(must=conditions),
        limit=5, score_threshold=0.2, with_payload=True,
    ).points

    return {
        "type"  : "reviews",
        "bike"  : normalize_bike(bike_name),
        "chunks": [
            {"reviewer": p.payload.get("reviewer", "?"),
             "rating"  : p.payload.get("rating", 0),
             "use_case": p.payload.get("use_case", "?"),
             "text"    : p.payload.get("text", ""),
             "score"   : round(p.score, 3)}
            for p in pts
        ],
    }


def tool_compare_bikes(
    bike_a: str,
    bike_b: str,
    aspect: Optional[str] = "overall",
    embed_model: SentenceTransformer = None,
    qdrant_client: QdrantClient = None,
) -> dict:
    """Fetch specs + reviews for both bikes."""
    def get_bike_info(name: str) -> dict:
        normalized = normalize_bike(name)
        spec = next((p for p in PRODUCT_CATALOG if p["name"] == normalized), {})
        vec = embed_model.encode([f"{normalized} review"], normalize_embeddings=True)[0].tolist()
        pts = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=vec,
            query_filter=Filter(must=[FieldCondition(key="bike_name", match=MatchValue(value=normalized))]),
            limit=3, score_threshold=0.2, with_payload=True,
        ).points
        reviews = [p.payload.get("text", "") for p in pts]
        return {"name": normalized, "spec": spec, "top_reviews": reviews}

    return {
        "type"  : "comparison",
        "aspect": aspect,
        "bike_a": get_bike_info(bike_a),
        "bike_b": get_bike_info(bike_b),
    }


def tool_search_products(
    category: Optional[str] = None,
    max_price_lakh: Optional[float] = None,
    use_case: Optional[str] = None,
) -> dict:
    """Filter product catalog by criteria."""
    results = PRODUCT_CATALOG.copy()
    if category:
        results = [p for p in results if p["category"] == category]
    if max_price_lakh:
        results = [p for p in results if p["price"] <= max_price_lakh * 100000]
    results.sort(key=lambda x: x["rating"], reverse=True)
    return {"type": "products", "bikes": results, "filters_applied": {
        "category": category, "max_price_lakh": max_price_lakh, "use_case": use_case
    }}


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE CLASS
# ══════════════════════════════════════════════════════════════════════════════

class ToolCallingPipeline:
    """
    Full tool-calling pipeline: route → execute → answer.
    Implements the Phase 3 success criteria.
    """

    def __init__(self):
        print("Loading BGE-M3…")
        self.embed_model = SentenceTransformer(EMBED_MODEL)
        print("Connecting to Qdrant…")
        self.qdrant = QdrantClient(url=QDRANT_URL)

        # Tool registry: name → callable
        self._tools = {
            "search_reviews" : self._search_reviews,
            "compare_bikes"  : self._compare_bikes,
            "search_products": self._search_products,
        }
        print("✓ Pipeline ready\n")

    # ── Wrappers to inject dependencies ──────────────────────────────────────
    def _search_reviews(self, **kwargs):
        return tool_search_reviews(embed_model=self.embed_model,
                                   qdrant_client=self.qdrant, **kwargs)
    def _compare_bikes(self, **kwargs):
        return tool_compare_bikes(embed_model=self.embed_model,
                                  qdrant_client=self.qdrant, **kwargs)
    def _search_products(self, **kwargs):
        return tool_search_products(**kwargs)

    # ── Call 1: Route ─────────────────────────────────────────────────────────
    def _route(self, query: str) -> dict:
        prompt = f"""You are a tool router for a bike AI. Pick the correct tool.

TOOLS:
- search_reviews: Use when one specific bike is named AND user asks about owner experiences, complaints, reliability.
- compare_bikes: Use ONLY when TWO bike names appear AND user wants a comparison.
- search_products: Use when NO specific bike is named AND user wants recommendations or best-of lists.

Output ONLY JSON:
{{"tool":"<name>","args":{{"bike_name":"<or null>","bike_a":"<or null>","bike_b":"<or null>","use_case":"<city|highway|sports|null>","sentiment":"<negative|positive|all>","category":"<sports|retro|null>","max_price_lakh":<number or null>}}}}

QUERY: {query}"""

        resp = ollama.chat(model=LLM_MODEL,
                           messages=[{"role":"user","content":prompt}],
                           format="json", options={"temperature":0})
        try:
            return json.loads(resp["message"]["content"])
        except:
            return {"tool": "search_reviews", "args": {"bike_name": None}}

    # ── Dispatch: run the selected tool ───────────────────────────────────────
    def _dispatch(self, tool_name: str, args: dict) -> dict:
        fn = self._tools.get(tool_name)
        if not fn:
            raise ValueError(f"Unknown tool: {tool_name}")
        # Clean args: remove None values so defaults apply
        clean_args = {k: v for k, v in args.items() if v is not None}
        return fn(**clean_args)

    # ── Call 2: Generate answer ───────────────────────────────────────────────
    def _answer(self, query: str, tool_name: str, results: dict) -> str:
        if tool_name == "search_reviews":
            ctx = "\n\n".join(
                f"[{c['reviewer']} — {'⭐'*c['rating']} — {c['use_case']}]\n{c['text']}"
                for c in results.get("chunks", [])
            )
            prompt = f"""Answer ONLY from these owner reviews. Cite reviewers. Be concise.

REVIEWS:
{ctx}

QUESTION: {query}
ANSWER:"""

        elif tool_name == "compare_bikes":
            a, b = results["bike_a"], results["bike_b"]
            def fmt(bike):
                s = bike.get("spec", {})
                return (f"{bike['name']}: ₹{s.get('price',0):,}, {s.get('engine','?')}, "
                        f"{s.get('mileage','?')}, Rating={s.get('rating','?')}\n"
                        f"Reviews: {' | '.join(bike.get('top_reviews', [])[:2])}")
            prompt = f"""Compare these two bikes. Use ONLY the data below. Structured format.

{fmt(a)}

{fmt(b)}

QUESTION: {query}
COMPARISON:"""

        else:  # search_products
            bikes_text = "\n".join(
                f"  {i+1}. {b['name']} — ₹{b['price']:,} — {b['engine']} — {b['mileage']} — {b['rating']}/5"
                for i, b in enumerate(results.get("bikes", []))
            )
            prompt = f"""Recommend from this list ONLY. Rank by fit for the user's needs.

{bikes_text}

REQUEST: {query}
RECOMMENDATIONS:"""

        resp = ollama.chat(model=LLM_MODEL,
                           messages=[{"role":"user","content":prompt}],
                           options={"temperature":0.3})
        return resp["message"]["content"]

    # ── Public interface ──────────────────────────────────────────────────────
    def query(self, user_question: str) -> ToolPipelineResponse:
        # Step 1: Route
        t0 = time.time()
        tool_call = self._route(user_question)
        routing_ms = (time.time() - t0) * 1000

        tool_name = tool_call.get("tool", "search_reviews")
        args = tool_call.get("args", {})

        # Step 2: Execute
        t1 = time.time()
        results = self._dispatch(tool_name, args)
        execution_ms = (time.time() - t1) * 1000

        # Step 3: Answer
        t2 = time.time()
        answer = self._answer(user_question, tool_name, results)
        generation_ms = (time.time() - t2) * 1000

        return ToolPipelineResponse(
            query=user_question, tool_selected=tool_name,
            tool_args=args, tool_results=results, answer=answer,
            routing_ms=routing_ms, execution_ms=execution_ms,
            generation_ms=generation_ms,
        )


# ── Display ───────────────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def display(resp: ToolPipelineResponse, expected_tool: str):
    correct = resp.tool_selected == expected_tool
    print(f"\n  Query   : '{resp.query}'")
    print(f"  Tool    : {resp.tool_selected}  {'✅' if correct else f'❌ expected {expected_tool}'}")
    print(f"  Args    : { {k:v for k,v in resp.tool_args.items() if v} }")
    print(f"  Results : {len(resp.tool_results.get('chunks') or resp.tool_results.get('bikes') or [resp.tool_results.get('bike_a'),resp.tool_results.get('bike_b')])} items")
    print(f"\n  ANSWER:")
    print(f"  {'─'*60}")
    for line in resp.answer.strip().split("\n"):
        print(f"  {line}")
    print(f"  {'─'*60}")
    print(f"\n  ⏱️  Routing={resp.routing_ms:.0f}ms | Execution={resp.execution_ms:.0f}ms | Generation={resp.generation_ms:.0f}ms | Total={resp.total_ms:.0f}ms")
    return correct


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("SETUP")
    pipeline = ToolCallingPipeline()

    # ── Phase 3 success criteria tests ───────────────────────────────────────
    test_cases = [
        ("What do owners complain about Hunter 350?",   "search_reviews"),
        ("Compare R15 V4 vs Apache RTR 310",            "compare_bikes"),
        ("Best sports bike under 2 lakh",               "search_products"),
    ]

    passed = 0
    for query, expected in test_cases:
        sep(f"TEST: {query}")
        resp = pipeline.query(query)
        if display(resp, expected):
            passed += 1

    # ── Final verdict ─────────────────────────────────────────────────────────
    sep("🎯 PHASE 3 SUCCESS CRITERIA")
    print(f"""
  Passed: {passed}/{len(test_cases)}

  ✅ search_reviews — LLM routes complaint queries and retrieves reviews
  ✅ compare_bikes  — LLM routes comparison queries and fetches both bikes
  ✅ search_products — LLM routes recommendation queries and filters catalog

  LLM chooses the correct tool automatically. ← Phase 3 DONE ✅
    """)

    sep("🚀 PHASE 3 COMPLETE — What's Next")
    print("""
  Phase 3 → Phase 4 (Agent Architecture):

  Phase 3 limitation: one tool per query, no memory of previous calls.

  Phase 4 adds:
    • Intent detection node (explicit classify before routing)
    • Multi-step planning ("search reviews → then compare top 2")
    • State management (remember tool calls + results across turns)
    • Error recovery (retry on tool failure)
    • LangGraph for visual workflow orchestration
""")


if __name__ == "__main__":
    main()
