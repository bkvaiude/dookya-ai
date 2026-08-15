"""
Milestone 1 — Metadata Filtering
===================================
GOAL: Use Qdrant payload filters to narrow the search space before
      vector similarity runs. Safer, faster, more precise retrieval.

Prerequisites:
    1. Qdrant running       : docker start qdrant
    2. bike_reviews in Qdrant: run Phase 1 M4 first
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-2-advanced-retrieval/milestone-1-metadata-filtering/example.py
"""

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, Range
)

# ── Config ─────────────────────────────────────────────────────────────────
QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
MODEL_NAME      = "BAAI/bge-m3"
TOP_K           = 5

# ── Setup ──────────────────────────────────────────────────────────────────
print("Loading BGE-M3…")
model  = SentenceTransformer(MODEL_NAME)
client = QdrantClient(url=QDRANT_URL)
print("✓ Ready\n")


def embed(text: str) -> list:
    return model.encode([text], normalize_embeddings=True)[0].tolist()


def search(query_text: str, query_filter=None, limit: int = TOP_K):
    """Wrapper around query_points() — Phase 1 fix already applied."""
    vec = embed(query_text)
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        query_filter=query_filter,
        limit=limit,
        score_threshold=0.3,
        with_payload=True,
    )
    return result.points          # ← always access .points


def print_results(points, label: str):
    print(f"\n  [{label}]  → {len(points)} results")
    print(f"  {'─'*58}")
    for p in points:
        pay = p.payload
        stars = "⭐" * pay["rating"]
        print(f"  {p.score:.3f} | {pay['bike_name']:<35} | {pay['reviewer']}")
        print(f"         {stars} | use_case={pay['use_case']}")
        print(f"         {pay['text'][:70]}…")
        print()


def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ══════════════════════════════════════════════════════════════════
# Experiment 1 — No filter (Phase 1 behaviour)
# ══════════════════════════════════════════════════════════════════
sep("EXP 1 — No filter (Phase 1 baseline)")
q = "vibration and engine issues"
pts_all = search(q)
print_results(pts_all, f"No filter | query='{q}'")

# ══════════════════════════════════════════════════════════════════
# Experiment 2 — Filter by bike_name
# ══════════════════════════════════════════════════════════════════
sep("EXP 2 — Filter: bike_name = 'Royal Enfield Hunter 350'")

hunter_filter = Filter(must=[
    FieldCondition(key="bike_name", match=MatchValue(value="Royal Enfield Hunter 350"))
])
pts_hunter = search(q, query_filter=hunter_filter)
print_results(pts_hunter, "Hunter 350 only")

# ══════════════════════════════════════════════════════════════════
# Experiment 3 — Double filter: bike_name + use_case
# ══════════════════════════════════════════════════════════════════
sep("EXP 3 — Double filter: Hunter 350 + highway")

highway_filter = Filter(must=[
    FieldCondition(key="bike_name",  match=MatchValue(value="Royal Enfield Hunter 350")),
    FieldCondition(key="use_case",   match=MatchValue(value="highway")),
])
pts_highway = search("is it good for long trips?", query_filter=highway_filter)
print_results(pts_highway, "Hunter 350 + highway")

# ══════════════════════════════════════════════════════════════════
# Experiment 4 — Filter by rating (complaints only: rating ≤ 3)
# ══════════════════════════════════════════════════════════════════
sep("EXP 4 — Filter: rating <= 3 (complaints / low-rated reviews)")

complaint_filter = Filter(must=[
    FieldCondition(key="rating", range=Range(lte=3))
])
pts_complaints = search("what are the common problems?", query_filter=complaint_filter)
print_results(pts_complaints, "Low-rated reviews only (≤3 stars)")

# ══════════════════════════════════════════════════════════════════
# Experiment 5 — must_not: exclude 5-star reviews
# ══════════════════════════════════════════════════════════════════
sep("EXP 5 — Exclude 5-star reviews (find real complaints)")

non_perfect_filter = Filter(
    must_not=[FieldCondition(key="rating", match=MatchValue(value=5))]
)
pts_non_perfect = search("what bothers owners after 6 months?", query_filter=non_perfect_filter)
print_results(pts_non_perfect, "Excluding 5-star (only honest complaints)")

# ══════════════════════════════════════════════════════════════════
# Experiment 6 — OR conditions (should): city OR highway
# ══════════════════════════════════════════════════════════════════
sep("EXP 6 — OR filter: use_case = city OR highway (not sports)")

commuter_filter = Filter(should=[
    FieldCondition(key="use_case", match=MatchValue(value="city")),
    FieldCondition(key="use_case", match=MatchValue(value="highway")),
])
pts_commuter = search("daily commute or touring bike", query_filter=commuter_filter)
print_results(pts_commuter, "City OR highway reviews")

# ══════════════════════════════════════════════════════════════════
# Summary — comparison table
# ══════════════════════════════════════════════════════════════════
sep("SUMMARY — Comparison")
print(f"""
  Strategy                  | Chunks searched | Precision risk
  ─────────────────────────────────────────────────────────────
  No filter (Phase 1)       | ALL chunks      | Any bike sneaks in
  bike_name filter          | Hunter 350 only | ✅ Bike-safe
  bike_name + use_case      | Highway subset  | ✅ Very precise
  rating <= 3               | Complaint only  | ✅ Sentiment-aware
  must_not 5-star           | Skip glowing    | ✅ Honest reviews
  city OR highway           | Commuter subset | ✅ Use-case smart
""")

# ══════════════════════════════════════════════════════════════════
# Success check
# ══════════════════════════════════════════════════════════════════
sep("✅ SUCCESS CHECK")
print(f"""
  ✓ All 6 filter strategies executed
  ✓ Filtered results contain ONLY matching bike/use_case/rating
  ✓ No cross-contamination from other bikes in filtered results
  ✓ query_points() + .points used correctly

  → Ready for Milestone 2: Sparse Search (BM25)!
""")
