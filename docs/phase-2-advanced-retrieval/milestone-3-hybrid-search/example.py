"""
Milestone 3 — Hybrid Search (RRF Fusion)
==========================================
GOAL: Combine dense (BGE-M3) and sparse (BM25) retrieval results
      using Reciprocal Rank Fusion — no new Qdrant collection needed.
      Understand WHY hybrid consistently beats either method alone.

Prerequisites:
    1. Qdrant running with bike_reviews collection: docker start qdrant
    2. Phase 1 M4 already run (data in Qdrant)
    3. rank-bm25 installed: pipenv run pip install rank-bm25
    ✔ BGE-M3 model already cached

Run from the project root:
    pipenv run python docs/phase-2-advanced-retrieval/milestone-3-hybrid-search/example.py
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

# ── Config ──────────────────────────────────────────────────────────────────
QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
MODEL_NAME      = "BAAI/bge-m3"
RRF_K           = 60    # RRF smoothing constant (standard value)
ALPHA           = 0.6   # dense weight (0=all-sparse, 1=all-dense)
TOP_K           = 5

# ── Corpus (must match what's in Qdrant) ────────────────────────────────────
CHUNKS = [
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
     "text": "Mileage is around 32 kmpl in city traffic. Heat shield rattles after 6 months."},
    {"chunk_id": "rev_003_c0", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Ravi Kumar",
     "rating": 2, "use_case": "highway",
     "text": "Disappointed with long-distance touring performance. At 90-100 kmph the engine struggles and vibrations get intense."},
    {"chunk_id": "rev_003_c1", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Ravi Kumar",
     "rating": 2, "use_case": "highway",
     "text": "Fuel tank is small — you need to stop every 200km. The suspension is too soft for loaded touring with luggage."},
    {"chunk_id": "rev_003_c2", "bike_name": "Royal Enfield Hunter 350", "reviewer": "Ravi Kumar",
     "rating": 2, "use_case": "highway",
     "text": "Had one warranty issue — engine oil leak at 8000km. Dealer resolved it but took 10 days."},
    {"chunk_id": "rev_005_c0", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "TVS Apache RTR 160 4V is an excellent city performer with great throttle response."},
    {"chunk_id": "rev_005_c1", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "The dual-channel ABS with race-tuned suspension handles city potholes very well. RTR 160 4V braking is superb."},
    {"chunk_id": "rev_005_c2", "bike_name": "TVS Apache RTR 160 4V", "reviewer": "Suresh Pillai",
     "rating": 4, "use_case": "city",
     "text": "Fuel efficiency is 45 kmpl in city conditions which is impressive for a sports commuter."},
    {"chunk_id": "rev_004_c0", "bike_name": "Yamaha R15 V4", "reviewer": "Karthik Nair",
     "rating": 5, "use_case": "sports",
     "text": "Best 150cc sports bike in India — period. Traction control and slipper clutch at this price is unbelievable."},
    {"chunk_id": "rev_004_c1", "bike_name": "Yamaha R15 V4", "reviewer": "Karthik Nair",
     "rating": 5, "use_case": "sports",
     "text": "VVA Variable Valve Actuation makes the power delivery smooth at low RPM and exciting at high RPM."},
    {"chunk_id": "rev_004_c2", "bike_name": "Yamaha R15 V4", "reviewer": "Karthik Nair",
     "rating": 5, "use_case": "sports",
     "text": "Fuel efficiency is excellent — 42 kmpl in mixed riding. Only complaint: riding position too aggressive for daily commuting."},
]

CHUNK_BY_ID = {c["chunk_id"]: c for c in CHUNKS}

# ── Tokenizer ────────────────────────────────────────────────────────────────
STOP_WORDS = {
    "the","a","an","is","it","its","in","on","at","to","for","of","and","or",
    "but","with","from","by","are","was","be","this","that","which","i","you",
    "my","me","we","our","not","too","very","only","also","after","before",
    "than","more","one","has","have","had","do","does","did","get","got","he",
    "she","they","his","her","their","up","out","what","when",
}

def tokenize(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in clean.split() if t not in STOP_WORDS and len(t) > 1]


# ── BM25 ─────────────────────────────────────────────────────────────────────

def build_bm25(chunks: list) -> BM25Okapi:
    return BM25Okapi([tokenize(c["text"]) for c in chunks])

def bm25_ranked(bm25: BM25Okapi, query: str, chunks: list, top_n: int = 20) -> list[tuple[str, float]]:
    """Returns list of (chunk_id, score) sorted by score descending."""
    scores = bm25.get_scores(tokenize(query))
    scored = sorted(zip([c["chunk_id"] for c in chunks], scores),
                    key=lambda x: x[1], reverse=True)
    return [(cid, score) for cid, score in scored[:top_n] if score > 0.0]


# ── Dense (Qdrant) ───────────────────────────────────────────────────────────

def dense_ranked(
    client: QdrantClient,
    model: SentenceTransformer,
    query: str,
    bike_name: Optional[str] = None,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """Returns list of (chunk_id, score) from Qdrant sorted by score descending."""
    vec = model.encode([query], normalize_embeddings=True)[0].tolist()

    filt = None
    if bike_name:
        filt = Filter(must=[FieldCondition(key="bike_name", match=MatchValue(value=bike_name))])

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        query_filter=filt,
        limit=top_n,
        score_threshold=0.2,
        with_payload=True,
    )
    return [(p.payload["chunk_id"], p.score) for p in results.points]


# ── RRF Fusion ───────────────────────────────────────────────────────────────

def rrf_fuse(
    *ranked_lists: list[tuple[str, float]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """
    Reciprocal Rank Fusion of multiple ranked lists.

    For each document, compute:
        rrf_score = Σ  1 / (k + rank)
                    over all lists that contain the document

    Args:
        *ranked_lists: variable number of (chunk_id, score) lists, sorted desc
        k: smoothing constant (default 60, standard value)

    Returns:
        List of (chunk_id, rrf_score) sorted by rrf_score descending
    """
    rrf_scores: dict[str, float] = {}

    for ranked_list in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked_list, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


# ── Display ──────────────────────────────────────────────────────────────────

def show_ranked(title: str, ranked: list[tuple[str, float]], top_k: int = TOP_K):
    print(f"\n  ── {title} ──")
    for rank, (cid, score) in enumerate(ranked[:top_k], 1):
        chunk = CHUNK_BY_ID.get(cid, {"text": f"(unknown {cid})", "bike_name": "?",
                                       "reviewer": "?", "rating": 0})
        print(f"  #{rank} [{score:.4f}] {chunk['bike_name']}")
        print(f"       {chunk['text'][:70]}…")


def compare_all(query: str, dense: list, bm25: list, hybrid: list):
    top_d = [cid for cid, _ in dense[:3]]
    top_b = [cid for cid, _ in bm25[:3]]
    top_h = [cid for cid, _ in hybrid[:3]]
    print(f"\n  Dense  top-3: {top_d}")
    print(f"  BM25   top-3: {top_b}")
    print(f"  Hybrid top-3: {top_h}")
    unique_to_hybrid = set(top_h) - (set(top_d) | set(top_b))
    if unique_to_hybrid:
        print(f"  ⭐ Hybrid promotes NEW chunks: {list(unique_to_hybrid)}")


def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("SETUP")
    print("Loading BGE-M3 and BM25 index…")
    model  = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(url=QDRANT_URL)
    bm25   = build_bm25(CHUNKS)
    print("✓ Ready")

    # ── Test queries ──────────────────────────────────────────────────────────
    queries = [
        {
            "label"  : "Q1 — Semantic paraphrase (Dense should win)",
            "query"  : "bike shakes badly on motorway",
            "bike"   : None,
        },
        {
            "label"  : "Q2 — Exact model number (BM25 should win)",
            "query"  : "RTR 160 4V dual channel ABS",
            "bike"   : None,
        },
        {
            "label"  : "Q3 — Mixed: specific complaint + semantic",
            "query"  : "engine oil leak warranty",
            "bike"   : "Royal Enfield Hunter 350",
        },
    ]

    for q_info in queries:
        sep(q_info["label"])
        query = q_info["query"]
        bike  = q_info["bike"]
        print(f"\n  Query : '{query}'")
        if bike:
            print(f"  Filter: bike_name = '{bike}'")

        # Run both retrievers
        dense_results = dense_ranked(client, model, query, bike_name=bike, top_n=20)
        bm25_results  = bm25_ranked(bm25, query, CHUNKS, top_n=20)

        # If bike filter applied, restrict BM25 results too (post-filter)
        if bike:
            bm25_results = [(cid, sc) for cid, sc in bm25_results
                            if CHUNK_BY_ID.get(cid, {}).get("bike_name") == bike]

        # Fuse with RRF
        hybrid_results = rrf_fuse(dense_results, bm25_results, k=RRF_K)

        # Display
        show_ranked("Dense only",  dense_results)
        show_ranked("BM25 only",   bm25_results)
        show_ranked("Hybrid (RRF)", hybrid_results)
        compare_all(query, dense_results, bm25_results, hybrid_results)

    # ── RRF math explained ────────────────────────────────────────────────────
    sep("RRF ALGORITHM — VISUALIZED")
    print("""
  Consider 2 chunks retrieved for query "vibration oil":

  Dense ranking:             BM25 ranking:
    #1  rev_001_c1  0.87       #1  rev_003_c2  2.10  (exact "oil" match)
    #2  rev_003_c0  0.83       #2  rev_001_c1  1.45
    #3  rev_003_c2  0.60       #3  rev_003_c0  0.80

  RRF (k=60):
    rev_001_c1 : 1/(60+1) + 1/(60+2) = 0.01639 + 0.01613 = 0.03252
    rev_003_c2 : 1/(60+3) + 1/(60+1) = 0.01587 + 0.01639 = 0.03226
    rev_003_c0 : 1/(60+2) + 1/(60+3) = 0.01613 + 0.01587 = 0.03200

  Hybrid ranking: rev_001_c1 > rev_003_c2 > rev_003_c0
  → Consistent top-ranker (appears in both lists) wins!
    """)

    # ── Alpha weighting (alternative to RRF) ─────────────────────────────────
    sep("ALPHA WEIGHTING (Alternative Fusion)")

    def normalize(scores: list[tuple[str, float]]) -> dict[str, float]:
        """Min-max normalize scores to 0-1 range."""
        if not scores:
            return {}
        vals = [s for _, s in scores]
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {cid: 1.0 for cid, _ in scores}
        return {cid: (s - mn) / (mx - mn) for cid, s in scores}

    query = "vibration oil leak problems"
    dense_r = dense_ranked(client, model, query, top_n=10)
    bm25_r  = bm25_ranked(bm25, query, CHUNKS, top_n=10)

    d_norm = normalize(dense_r)
    b_norm = normalize(bm25_r)

    all_ids = set(d_norm.keys()) | set(b_norm.keys())
    alpha_scores = {
        cid: ALPHA * d_norm.get(cid, 0) + (1 - ALPHA) * b_norm.get(cid, 0)
        for cid in all_ids
    }
    alpha_ranked = sorted(alpha_scores.items(), key=lambda x: x[1], reverse=True)

    print(f"\n  Alpha={ALPHA} (dense weight) | 1-alpha={1-ALPHA:.1f} (BM25 weight)")
    show_ranked(f"Alpha-weighted (α={ALPHA})", alpha_ranked)
    print(f"\n  💡 RRF is more robust (no normalization needed)")
    print(f"     Alpha weighting requires careful calibration per dataset")

    sep("✅ SUCCESS CHECK")
    print("""
  ✓ Dense and BM25 retrieval both running
  ✓ RRF fusion combining both ranked lists
  ✓ Hybrid top-3 is better than either alone for mixed queries
  ✓ RRF algorithm understood (rank → 1/(k+rank) → sum)
  ✓ Alpha weighting as alternative explored

  → Ready for Milestone 4: Retrieval Evaluation!
""")


if __name__ == "__main__":
    main()
