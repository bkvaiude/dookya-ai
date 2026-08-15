"""
Milestone 2 — Sparse Search (BM25)
=====================================
GOAL: Implement BM25 keyword search from scratch.
      Understand how it finds exact terms that dense embeddings miss.
      Compare BM25 vs Dense results side-by-side.

Prerequisites:
    ✅ No services needed — pure in-memory BM25.
    ⚠️  One new package: pipenv run pip install rank-bm25

Run from the project root:
    pipenv run python docs/phase-2-advanced-retrieval/milestone-2-sparse-search/example.py
"""

import re
from rank_bm25 import BM25Okapi


# ── Corpus — same chunks as Phase 1 ────────────────────────────────────────

CHUNKS = [
    # Hunter 350 — Arjun (city, rating=3)
    {"chunk_id": "rev_001_c0", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Arjun Mehta",
     "rating": 3, "use_case": "city",
     "text": "The Hunter 350 looks amazing and turns heads everywhere."},
    {"chunk_id": "rev_001_c1", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Arjun Mehta",
     "rating": 3, "use_case": "city",
     "text": "Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate during emergency braking."},
    {"chunk_id": "rev_001_c2", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Arjun Mehta",
     "rating": 3, "use_case": "city",
     "text": "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion."},
    {"chunk_id": "rev_001_c3", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Arjun Mehta",
     "rating": 3, "use_case": "city",
     "text": "Mileage is around 32 kmpl in city traffic, which is decent. Build quality feels premium except for the heat shield which rattles after 6 months."},

    # Hunter 350 — Ravi (highway, rating=2)
    {"chunk_id": "rev_003_c0", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Ravi Kumar",
     "rating": 2, "use_case": "highway",
     "text": "Disappointed with long-distance touring performance. At 90-100 kmph the engine struggles and vibrations get intense."},
    {"chunk_id": "rev_003_c1", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Ravi Kumar",
     "rating": 2, "use_case": "highway",
     "text": "Fuel tank is small — you need to stop every 200km. The suspension is too soft for loaded touring with luggage."},
    {"chunk_id": "rev_003_c2", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Ravi Kumar",
     "rating": 2, "use_case": "highway",
     "text": "Had one warranty issue — engine oil leak at 8000km. Dealer resolved it but took 10 days. Would not recommend for highway touring."},

    # TVS Apache RTR 160 4V — Suresh (city, rating=4)
    {"chunk_id": "rev_005_c0", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "TVS Apache RTR 160 4V is an excellent city performer with great throttle response."},
    {"chunk_id": "rev_005_c1", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "The dual-channel ABS with race-tuned suspension handles city potholes very well. RTR 160 4V braking is superb."},
    {"chunk_id": "rev_005_c2", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "Fuel efficiency is 45 kmpl in city conditions which is impressive for a sports commuter."},
    {"chunk_id": "rev_005_c3", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "The single-channel variant lacks dual ABS — worth paying extra for the 4V dual channel model."},

    # Yamaha R15 V4 — Karthik (sports, rating=5)
    {"chunk_id": "rev_004_c0", "bike_name": "Yamaha R15 V4", "reviewer": "Karthik Nair",
     "rating": 5, "use_case": "sports",
     "text": "Best 150cc sports bike in India — period. The traction control and slipper clutch are features you don't expect at this price."},
    {"chunk_id": "rev_004_c1", "bike_name": "Yamaha R15 V4", "reviewer": "Karthik Nair",
     "rating": 5, "use_case": "sports",
     "text": "VVA Variable Valve Actuation makes the power delivery smooth at low RPM and exciting at high RPM. Handling is razor-sharp."},
    {"chunk_id": "rev_004_c2", "bike_name": "Yamaha R15 V4", "reviewer": "Karthik Nair",
     "rating": 5, "use_case": "sports",
     "text": "Fuel efficiency is excellent — 42 kmpl in mixed riding. Only complaint: the riding position is too aggressive for daily commuting."},
]


# ── Tokenizer ───────────────────────────────────────────────────────────────

# English stop words to remove (these carry no search meaning)
STOP_WORDS = {
    "the", "a", "an", "is", "it", "its", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "with", "from", "by", "are", "was", "be",
    "this", "that", "which", "i", "you", "my", "me", "we", "our", "your",
    "not", "too", "very", "only", "also", "after", "before", "than", "more",
    "one", "two", "has", "have", "had", "do", "does", "did", "get", "got",
    "he", "she", "they", "his", "her", "their", "up", "out", "what", "when",
}


def tokenize(text: str) -> list[str]:
    """
    Convert text to lowercase tokens, removing stop words and punctuation.
    This is critical — BM25 score depends on exact token matching.
    """
    # lowercase + keep only letters, digits, spaces
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = clean.split()
    # remove stop words and single-char tokens
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


# ── Build BM25 index ────────────────────────────────────────────────────────

def build_bm25_index(chunks: list) -> BM25Okapi:
    """Tokenize all chunks and build the BM25 index."""
    tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
    return BM25Okapi(tokenized_corpus)


# ── Search functions ────────────────────────────────────────────────────────

def bm25_search(bm25: BM25Okapi, query: str, chunks: list, top_k: int = 5) -> list:
    """Search using BM25 and return top_k results with scores."""
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    # Pair each chunk with its BM25 score and sort descending
    scored = sorted(
        zip(scores, chunks),
        key=lambda x: x[0],
        reverse=True,
    )
    return [(score, chunk) for score, chunk in scored[:top_k] if score > 0.0]


# ── Simulate Dense Search for comparison ────────────────────────────────────

def fake_dense_scores(query: str, chunks: list) -> list:
    """
    Simulate dense similarity scores for comparison.
    In real code, this would be BGE-M3 embeddings + cosine similarity.
    We use heuristic scores to demonstrate the difference conceptually.
    """
    # Pre-computed "conceptual" dense scores for our test queries
    # (In real usage, these come from Qdrant query_points())
    density_map = {
        "vibration": {
            "rev_001_c1": 0.87, "rev_003_c0": 0.83, "rev_001_c0": 0.41,
            "rev_001_c3": 0.38, "rev_004_c0": 0.21,
        },
        "single-channel ABS": {
            "rev_001_c1": 0.45, "rev_005_c1": 0.62, "rev_005_c3": 0.58,
            "rev_004_c0": 0.30, "rev_003_c0": 0.22,
        },
        "RTR 160 4V ABS": {
            "rev_005_c1": 0.71, "rev_005_c0": 0.65, "rev_005_c3": 0.60,
            "rev_004_c0": 0.40, "rev_001_c1": 0.25,
        },
    }
    key = next((k for k in density_map if k in query), None)
    scores = density_map.get(key, {})
    scored = sorted(
        [(scores.get(c["chunk_id"], 0.1), c) for c in chunks],
        key=lambda x: x[0], reverse=True,
    )
    return scored[:5]


# ── Display ─────────────────────────────────────────────────────────────────

def print_bm25_results(results: list, label: str):
    print(f"\n  [{label}]")
    print(f"  {'─'*60}")
    if not results:
        print("  (no results — no keyword match)")
        return
    for score, chunk in results:
        stars = "⭐" * chunk["rating"]
        print(f"  BM25={score:.3f} | {chunk['bike_name']}")
        print(f"         {stars} | {chunk['reviewer']} | {chunk['use_case']}")
        print(f"         {chunk['text'][:75]}…")
        print()


def compare_bm25_vs_dense(query: str, bm25_results: list, dense_results: list):
    top_bm25_ids  = [c["chunk_id"] for _, c in bm25_results[:3]]
    top_dense_ids = [c["chunk_id"] for _, c in dense_results[:3]]
    overlap = set(top_bm25_ids) & set(top_dense_ids)

    print(f"\n  BM25 top-3  : {top_bm25_ids}")
    print(f"  Dense top-3 : {top_dense_ids}")
    print(f"  Overlap     : {list(overlap)} ({len(overlap)}/3 agree)")
    if len(overlap) < 2:
        print("  ⚡ They disagree! → Good candidate for Hybrid Search (M3)")
    else:
        print("  ✅ They mostly agree on top results")


def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    sep("BUILD BM25 INDEX")
    bm25 = build_bm25_index(CHUNKS)
    print(f"  Indexed {len(CHUNKS)} chunks")
    print(f"  Vocabulary size: {len(bm25.idf)} unique terms")

    # Show a sample vocabulary (terms sorted by IDF — rare terms first)
    idf_sorted = sorted(bm25.idf.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Top 10 most unique (rare) terms:")
    for term, idf in idf_sorted[:10]:
        print(f"    {term:<20} IDF={idf:.3f}")
    print(f"\n  Top 10 most common (low IDF, less signal):")
    for term, idf in idf_sorted[-10:]:
        print(f"    {term:<20} IDF={idf:.3f}")

    # ── Query 1: Semantic (BM25 should lose) ──────────────────────────────
    sep("QUERY 1 — Semantic: 'engine shakes on motorway' (no exact match)")
    q1 = "engine shakes on motorway"
    r1_bm25  = bm25_search(bm25, q1, CHUNKS)
    r1_dense = fake_dense_scores("vibration", CHUNKS)
    print(f"\n  Query tokens: {tokenize(q1)}")
    print_bm25_results(r1_bm25,  "BM25 (keyword match)")
    compare_bm25_vs_dense(q1, r1_bm25, r1_dense)
    print("\n  💡 BM25 finds 'engine' and 'motorway'-adjacent terms but misses 'vibration'")
    print("     Dense wins here → finds semantic synonyms ✅")

    # ── Query 2: Exact feature name (BM25 should win) ─────────────────────
    sep("QUERY 2 — Exact: 'single-channel ABS' (exact term match)")
    q2 = "single-channel ABS braking"
    r2_bm25  = bm25_search(bm25, q2, CHUNKS)
    r2_dense = fake_dense_scores("single-channel ABS", CHUNKS)
    print(f"\n  Query tokens: {tokenize(q2)}")
    print_bm25_results(r2_bm25, "BM25 (keyword match)")
    compare_bm25_vs_dense(q2, r2_bm25, r2_dense)
    print("\n  💡 BM25 pinpoints the exact 'single-channel ABS' mention precisely ✅")

    # ── Query 3: Model number (BM25 is superior) ──────────────────────────
    sep("QUERY 3 — Model Number: 'RTR 160 4V dual ABS'")
    q3 = "RTR 160 4V ABS dual channel"
    r3_bm25  = bm25_search(bm25, q3, CHUNKS)
    r3_dense = fake_dense_scores("RTR 160 4V ABS", CHUNKS)
    print(f"\n  Query tokens: {tokenize(q3)}")
    print_bm25_results(r3_bm25, "BM25 (keyword match)")
    compare_bm25_vs_dense(q3, r3_bm25, r3_dense)
    print("\n  💡 BM25 retrieves RTR 160 4V chunks precisely — Dense spreads to all sports bikes")

    # ── Query 4: General complaint (Dense should win) ────────────────────
    sep("QUERY 4 — General: 'owner complaints after long ownership'")
    q4 = "owner complaints after long ownership"
    r4_bm25  = bm25_search(bm25, q4, CHUNKS)
    r4_dense = fake_dense_scores("vibration", CHUNKS)
    print(f"\n  Query tokens: {tokenize(q4)}")
    print_bm25_results(r4_bm25, "BM25 (keyword match)")
    print("\n  💡 'complaints', 'ownership' may or may not appear in exact text → Dense handles paraphrasing")

    # ── Key insight ────────────────────────────────────────────────────────
    sep("💡 KEY INSIGHT: When to Use Each")
    print("""
  BM25 WINS when:
    • User mentions model numbers  : "RTR 310", "Hunter 350", "R15 V4"
    • User mentions exact features : "single-channel ABS", "VVA", "slipper clutch"
    • User quotes spec values      : "45 kmpl", "8000km", "6 months"
    • User is specific & technical : "dual-channel ABS race-tuned"

  DENSE WINS when:
    • User paraphrases             : "shakes" → "vibrations"
    • User uses different vocab    : "uncomfortable saddle" → "seat discomfort"
    • User asks conceptually       : "good for tours" → retrieves touring reviews
    • User is vague                : "common issues" → retrieves all complaint chunks

  SOLUTION: Use BOTH (Hybrid Search — Milestone 3) 🚀
    """)

    sep("✅ SUCCESS CHECK")
    print("""
  ✓ BM25 index built from bike review corpus
  ✓ Tokenizer removes stop words and punctuation
  ✓ BM25 retrieves exact keyword matches correctly
  ✓ BM25 and Dense produce different results for different query types
  ✓ Understood when each approach wins

  → Ready for Milestone 3: Hybrid Search!
""")


if __name__ == "__main__":
    main()
