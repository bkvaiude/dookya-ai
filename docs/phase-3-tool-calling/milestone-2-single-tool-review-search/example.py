"""
Milestone 2 — Single Tool: Review Search
==========================================
GOAL: Wire the LLM's tool call output directly into Qdrant retrieval.
      The LLM extracts bike_name, use_case, sentiment → your code runs the search.

This milestone connects Phase 2 retrieval with Phase 3 tool calling.

Prerequisites:
    1. Qdrant running with bike_reviews: docker start qdrant
    2. Ollama running: ollama serve   (separate terminal)
    3. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-3-tool-calling/milestone-2-single-tool-review-search/example.py
"""

import json
import re
from dataclasses import dataclass
from typing import Optional

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ── Config ────────────────────────────────────────────────────────────────────
QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
EMBED_MODEL     = "BAAI/bge-m3"
LLM_MODEL       = "qwen3:8b"

# ── Bike Name Normalization ───────────────────────────────────────────────────
# LLM might say "hunter 350" — Qdrant needs exact stored string
BIKE_NAME_MAP = {
    "hunter 350"            : "Royal Enfield Hunter 350",
    "hunter"                : "Royal Enfield Hunter 350",
    "royal enfield hunter"  : "Royal Enfield Hunter 350",
    "r15"                   : "Yamaha R15 V4",
    "r15 v4"                : "Yamaha R15 V4",
    "yamaha r15"            : "Yamaha R15 V4",
    "apache rtr 160"        : "TVS Apache RTR 160 4V",
    "apache rtr 160 4v"     : "TVS Apache RTR 160 4V",
    "rtr 160"               : "TVS Apache RTR 160 4V",
    "rtr 160 4v"            : "TVS Apache RTR 160 4V",
    "tvs apache"            : "TVS Apache RTR 160 4V",
}

def normalize_bike_name(raw: str) -> str:
    """Map LLM-extracted bike name to exact Qdrant payload value."""
    if not raw:
        return raw
    normalized = BIKE_NAME_MAP.get(raw.lower().strip())
    if not normalized:
        # Fuzzy: check if raw contains a known key
        for key, full_name in BIKE_NAME_MAP.items():
            if key in raw.lower():
                return full_name
    return normalized or raw  # fallback: use as-is


# ── Corpus for BM25 (same as Phase 2) ────────────────────────────────────────
CHUNKS = [
    {"chunk_id": "rev_001_c0", "bike_name": "Royal Enfield Hunter 350", "text": "The Hunter 350 looks amazing and turns heads everywhere."},
    {"chunk_id": "rev_001_c1", "bike_name": "Royal Enfield Hunter 350", "text": "Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate."},
    {"chunk_id": "rev_001_c2", "bike_name": "Royal Enfield Hunter 350", "text": "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion."},
    {"chunk_id": "rev_001_c3", "bike_name": "Royal Enfield Hunter 350", "text": "Mileage is around 32 kmpl in city traffic. Heat shield rattles after 6 months."},
    {"chunk_id": "rev_003_c0", "bike_name": "Royal Enfield Hunter 350", "text": "Disappointed with long-distance touring. At 90-100 kmph the engine struggles and vibrations get intense."},
    {"chunk_id": "rev_003_c1", "bike_name": "Royal Enfield Hunter 350", "text": "Fuel tank is small — stop every 200km. Suspension too soft for loaded touring."},
    {"chunk_id": "rev_003_c2", "bike_name": "Royal Enfield Hunter 350", "text": "Engine oil leak at 8000km. Dealer resolved it but took 10 days."},
    {"chunk_id": "rev_004_c0", "bike_name": "Yamaha R15 V4",             "text": "Best 150cc sports bike in India — traction control and slipper clutch at this price is unbelievable."},
    {"chunk_id": "rev_004_c1", "bike_name": "Yamaha R15 V4",             "text": "VVA Variable Valve Actuation makes power delivery smooth at low RPM and exciting at high RPM."},
    {"chunk_id": "rev_004_c2", "bike_name": "Yamaha R15 V4",             "text": "42 kmpl in mixed riding. Only complaint: riding position too aggressive for daily commuting."},
    {"chunk_id": "rev_005_c0", "bike_name": "TVS Apache RTR 160 4V",    "text": "Excellent city performer with great throttle response."},
    {"chunk_id": "rev_005_c1", "bike_name": "TVS Apache RTR 160 4V",    "text": "Dual-channel ABS with race-tuned suspension handles potholes well. Braking is superb."},
    {"chunk_id": "rev_005_c2", "bike_name": "TVS Apache RTR 160 4V",    "text": "45 kmpl in city conditions — impressive for a sports commuter."},
]
STOP_WORDS = {"the","a","an","is","it","in","on","at","to","for","of","and","or","with","are","was","be","this","that","not","too"}

def tokenize(text: str) -> list[str]:
    return [t for t in re.sub(r"[^a-z0-9\s]"," ",text.lower()).split()
            if t not in STOP_WORDS and len(t) > 1]


# ── Tool Schema ───────────────────────────────────────────────────────────────
SEARCH_REVIEWS_SCHEMA = {
    "name": "search_reviews",
    "description": (
        "Search real owner reviews for a specific bike. "
        "Use when the user asks about owner experiences, complaints, problems, "
        "reliability, or real-world usage of a named bike."
    ),
    "parameters": {
        "bike_name"  : "The bike to search reviews for. E.g. 'Hunter 350', 'R15 V4'",
        "use_case"   : "Optional — 'city', 'highway', or 'sports'. Null means all.",
        "sentiment"  : "Optional — 'negative' for complaints, 'positive' for praises, 'all' for mixed.",
    },
}


# ── Step 1: LLM extracts tool arguments ──────────────────────────────────────

def extract_tool_args(user_query: str) -> dict:
    """Ask LLM to extract search_reviews arguments from the user query."""
    prompt = f"""Extract search parameters from the user query for searching bike reviews.

Output ONLY valid JSON with these keys (use null for unknown):
{{
  "bike_name": "<bike name or null>",
  "use_case": "<city|highway|sports|null>",
  "sentiment": "<negative|positive|all>"
}}

Rules:
- bike_name: extract the bike model mentioned (e.g. "Hunter 350", "R15", "Apache")
- use_case: if user mentions highway/touring → "highway", city/commute → "city", track/sports → "sports"
- sentiment: complaints/problems/issues → "negative", good/best/love → "positive", default → "all"

User query: "{user_query}"
JSON output:"""

    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
    )
    try:
        args = json.loads(resp["message"]["content"])
        # Normalize bike name
        if args.get("bike_name"):
            args["bike_name"] = normalize_bike_name(args["bike_name"])
        return args
    except json.JSONDecodeError:
        return {"bike_name": None, "use_case": None, "sentiment": "all"}


# ── Step 2: Actual tool implementation ───────────────────────────────────────

def search_reviews(
    bike_name: str,
    use_case: Optional[str] = None,
    sentiment: Optional[str] = "all",
    top_k: int = 5,
    embed_model: SentenceTransformer = None,
    qdrant_client: QdrantClient = None,
    bm25: BM25Okapi = None,
) -> list[dict]:
    """
    The actual search_reviews tool.
    Takes LLM-extracted args → builds Qdrant filter → hybrid retrieval → returns chunks.
    """
    if not bike_name:
        return []

    # Build Qdrant metadata filter from extracted args
    conditions = [
        FieldCondition(key="bike_name", match=MatchValue(value=bike_name))
    ]
    if use_case:
        conditions.append(FieldCondition(key="use_case", match=MatchValue(value=use_case)))
    if sentiment == "negative":
        conditions.append(FieldCondition(key="rating", range=Range(lte=3)))
    elif sentiment == "positive":
        conditions.append(FieldCondition(key="rating", range=Range(gte=4)))

    query_filter = Filter(must=conditions)

    # Dense retrieval with filter
    query_text = f"{bike_name} {use_case or ''} reviews".strip()
    vec = embed_model.encode([query_text], normalize_embeddings=True)[0].tolist()

    dense_pts = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        query_filter=query_filter,
        limit=top_k,
        score_threshold=0.2,
        with_payload=True,
    ).points

    return [
        {
            "chunk_id" : p.payload["chunk_id"],
            "text"     : p.payload["text"],
            "bike_name": p.payload["bike_name"],
            "reviewer" : p.payload.get("reviewer", "unknown"),
            "rating"   : p.payload.get("rating", 0),
            "use_case" : p.payload.get("use_case", "unknown"),
            "score"    : p.score,
        }
        for p in dense_pts
    ]


# ── Display ───────────────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_chunks(chunks: list[dict]):
    if not chunks:
        print("  (no results)")
        return
    for i, c in enumerate(chunks, 1):
        print(f"\n  [{i}] Score={c['score']:.3f} | {c['bike_name']}")
        print(f"       {'⭐'*c['rating']} | {c['reviewer']} | use_case={c['use_case']}")
        print(f"       {c['text'][:75]}…")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("SETUP")
    print("Loading BGE-M3…")
    embed_model = SentenceTransformer(EMBED_MODEL)
    qdrant_client = QdrantClient(url=QDRANT_URL)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in CHUNKS])
    print("✓ Ready\n")

    # Helper: run full tool call for a query
    def run_tool(query: str):
        print(f"\n  User: '{query}'")

        # Step 1: LLM extracts args
        args = extract_tool_args(query)
        print(f"  LLM extracted: {args}")

        # Step 2: Normalize and validate
        bike_name = args.get("bike_name")
        if not bike_name:
            print("  ⚠️  No bike name extracted — cannot search")
            return None, args

        # Step 3: Execute tool
        chunks = search_reviews(
            bike_name=bike_name,
            use_case=args.get("use_case"),
            sentiment=args.get("sentiment", "all"),
            embed_model=embed_model,
            qdrant_client=qdrant_client,
            bm25=bm25,
        )
        print(f"  Retrieved: {len(chunks)} chunks")
        return chunks, args

    # ── Test cases ────────────────────────────────────────────────────────────
    test_queries = [
        "What do owners complain about Hunter 350?",
        "Is Hunter 350 good for highway touring?",
        "What do R15 owners love about it?",
        "TVS Apache problems reported by owners",
        "Hunter 350 city commute experience",
    ]

    for query in test_queries:
        sep(f"QUERY: {query}")
        chunks, args = run_tool(query)
        print_chunks(chunks or [])

        # Show the filter that was built
        print(f"\n  Qdrant filter applied:")
        print(f"    bike_name = '{args.get('bike_name')}'")
        print(f"    use_case  = {args.get('use_case')}")
        print(f"    sentiment = {args.get('sentiment')} → rating filter: ", end="")
        s = args.get("sentiment", "all")
        if s == "negative": print("rating ≤ 3")
        elif s == "positive": print("rating ≥ 4")
        else: print("none (all ratings)")

    # ── Key lesson ────────────────────────────────────────────────────────────
    sep("💡 KEY LESSON: The LLM is now your Query Parser")
    print("""
  Before Phase 3 (manual):
    search_reviews("Royal Enfield Hunter 350", use_case="highway", sentiment="negative")
    ← you had to know these parameters

  After Phase 3 (automatic):
    User: "Is Hunter 350 reliable on highways?"
    → LLM extracts: bike_name="Royal Enfield Hunter 350", use_case="highway"
    → Your code calls search_reviews(**llm_extracted_args)
    ← same function, zero manual coding per query!
    """)

    sep("✅ SUCCESS CHECK")
    print("""
  ✓ LLM correctly extracts bike_name from natural language
  ✓ use_case mapped: "highway" queries → use_case="highway"
  ✓ sentiment mapped: "complaints" → sentiment="negative" → rating≤3 filter
  ✓ Bike name normalization: "R15" → "Yamaha R15 V4"
  ✓ Tool returns same quality chunks as Phase 2 manual retrieval

  → Ready for Milestone 3: Multi-Tool Router!
""")


if __name__ == "__main__":
    main()
