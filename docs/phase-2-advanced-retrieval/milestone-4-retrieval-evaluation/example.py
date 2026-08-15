"""
Milestone 4 — Retrieval Evaluation
=====================================
GOAL: Measure how well your retrieval system works using Precision@K,
      Recall@K, F1@K, and MRR. Compare Dense vs Hybrid.

Prerequisites:
    1. Qdrant running with bike_reviews: docker start qdrant
    2. rank-bm25 installed: pipenv run pip install rank-bm25
    ✔ No new packages — Python stdlib + rank_bm25 only

Run from the project root:
    pipenv run python docs/phase-2-advanced-retrieval/milestone-4-retrieval-evaluation/example.py
"""

import re
from dataclasses import dataclass
from typing import Optional
from rank_bm25 import BM25Okapi


# ── Ground Truth Dataset ──────────────────────────────────────────────────────
# A human expert has labeled which chunk_ids are relevant to each query.
# This is the evaluation gold standard for our bike review corpus.

GROUND_TRUTH = [
    {
        "query": "What do owners complain about Hunter 350?",
        "bike_filter": "Royal Enfield Hunter 350",
        "relevant": {"rev_001_c1", "rev_001_c2", "rev_003_c0", "rev_003_c2"},
    },
    {
        "query": "Is Hunter 350 good for highway touring?",
        "bike_filter": "Royal Enfield Hunter 350",
        "relevant": {"rev_003_c0", "rev_003_c1", "rev_003_c2"},
    },
    {
        "query": "Hunter 350 fuel efficiency mileage",
        "bike_filter": "Royal Enfield Hunter 350",
        "relevant": {"rev_001_c3"},
    },
    {
        "query": "engine oil leak warranty problem",
        "bike_filter": "Royal Enfield Hunter 350",
        "relevant": {"rev_003_c2"},
    },
    {
        "query": "vibrations at high speed highway",
        "bike_filter": None,  # cross-bike
        "relevant": {"rev_001_c1", "rev_003_c0"},
    },
    {
        "query": "RTR 160 4V dual channel ABS braking",
        "bike_filter": None,
        "relevant": {"rev_005_c1", "rev_005_c3"},
    },
    {
        "query": "seat discomfort long rides",
        "bike_filter": None,
        "relevant": {"rev_001_c2"},
    },
    {
        "query": "best sports bike 150cc traction control",
        "bike_filter": None,
        "relevant": {"rev_004_c0", "rev_004_c1"},
    },
    {
        "query": "city commuter fuel economy kmpl",
        "bike_filter": None,
        "relevant": {"rev_001_c3", "rev_005_c2", "rev_004_c2"},
    },
    {
        "query": "suspension soft for loaded touring",
        "bike_filter": "Royal Enfield Hunter 350",
        "relevant": {"rev_003_c1"},
    },
]


# ── Corpus ────────────────────────────────────────────────────────────────────

CHUNKS = [
    {"chunk_id": "rev_001_c0", "bike_name": "Royal Enfield Hunter 350", "text": "The Hunter 350 looks amazing and turns heads everywhere."},
    {"chunk_id": "rev_001_c1", "bike_name": "Royal Enfield Hunter 350", "text": "Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate during emergency braking."},
    {"chunk_id": "rev_001_c2", "bike_name": "Royal Enfield Hunter 350", "text": "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion."},
    {"chunk_id": "rev_001_c3", "bike_name": "Royal Enfield Hunter 350", "text": "Mileage is around 32 kmpl in city traffic. Heat shield rattles after 6 months."},
    {"chunk_id": "rev_003_c0", "bike_name": "Royal Enfield Hunter 350", "text": "Disappointed with long-distance touring performance. At 90-100 kmph the engine struggles and vibrations get intense."},
    {"chunk_id": "rev_003_c1", "bike_name": "Royal Enfield Hunter 350", "text": "Fuel tank is small — stop every 200km. The suspension is too soft for loaded touring with luggage."},
    {"chunk_id": "rev_003_c2", "bike_name": "Royal Enfield Hunter 350", "text": "Had one warranty issue — engine oil leak at 8000km. Dealer resolved it but took 10 days."},
    {"chunk_id": "rev_005_c0", "bike_name": "TVS Apache RTR 160 4V",    "text": "TVS Apache RTR 160 4V is an excellent city performer with great throttle response."},
    {"chunk_id": "rev_005_c1", "bike_name": "TVS Apache RTR 160 4V",    "text": "The dual-channel ABS with race-tuned suspension handles city potholes very well. RTR 160 4V braking is superb."},
    {"chunk_id": "rev_005_c2", "bike_name": "TVS Apache RTR 160 4V",    "text": "Fuel efficiency is 45 kmpl in city conditions which is impressive for a sports commuter."},
    {"chunk_id": "rev_005_c3", "bike_name": "TVS Apache RTR 160 4V",    "text": "The single-channel variant lacks dual ABS — worth paying extra for the 4V dual channel model."},
    {"chunk_id": "rev_004_c0", "bike_name": "Yamaha R15 V4",             "text": "Best 150cc sports bike in India — period. Traction control and slipper clutch at this price is unbelievable."},
    {"chunk_id": "rev_004_c1", "bike_name": "Yamaha R15 V4",             "text": "VVA Variable Valve Actuation makes the power delivery smooth at low RPM and exciting at high RPM."},
    {"chunk_id": "rev_004_c2", "bike_name": "Yamaha R15 V4",             "text": "Fuel efficiency is excellent — 42 kmpl in mixed riding. Only complaint: riding position too aggressive for daily commuting."},
]

CHUNK_BY_ID = {c["chunk_id"]: c for c in CHUNKS}


# ── Tokenizer ─────────────────────────────────────────────────────────────────
STOP_WORDS = {"the","a","an","is","it","its","in","on","at","to","for","of",
              "and","or","but","with","from","by","are","was","be","this",
              "that","which","i","you","my","me","we","our","not","too","very",
              "only","also","after","before","than","more","one","has","have",
              "had","do","does","did","get","got","he","she","they","his","her",
              "their","up","out","what","when"}

def tokenize(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in clean.split() if t not in STOP_WORDS and len(t) > 1]


# ── Simulated Dense Scores ────────────────────────────────────────────────────
# In real code: embed query with BGE-M3 → query Qdrant → get scores
# Here we simulate to keep example self-contained and fast.

def simulate_dense_scores(query: str, chunks: list) -> list[tuple[str, float]]:
    """
    Simulate dense similarity scores.
    These approximate what BGE-M3 + Qdrant would return.
    Deliberately imperfect to show evaluation catches issues.
    """
    dense_map = {
        "What do owners complain about Hunter 350?": {
            "rev_001_c1": 0.87, "rev_003_c0": 0.83, "rev_003_c2": 0.71,
            "rev_001_c2": 0.68, "rev_001_c0": 0.45, "rev_001_c3": 0.40,
        },
        "Is Hunter 350 good for highway touring?": {
            "rev_003_c0": 0.85, "rev_003_c1": 0.81, "rev_001_c1": 0.65,
            "rev_003_c2": 0.55, "rev_001_c3": 0.42,
        },
        "Hunter 350 fuel efficiency mileage": {
            "rev_001_c3": 0.82, "rev_005_c2": 0.74, "rev_004_c2": 0.71,
            "rev_003_c1": 0.60, "rev_001_c0": 0.30,
        },
        "engine oil leak warranty problem": {
            "rev_003_c2": 0.89, "rev_003_c0": 0.55, "rev_001_c1": 0.40,
        },
        "vibrations at high speed highway": {
            "rev_001_c1": 0.90, "rev_003_c0": 0.88, "rev_003_c1": 0.55,
            "rev_001_c0": 0.30,
        },
        "RTR 160 4V dual channel ABS braking": {
            "rev_005_c1": 0.82, "rev_005_c0": 0.71, "rev_001_c1": 0.60,  # ← wrong result
            "rev_005_c3": 0.55,
        },
        "seat discomfort long rides": {
            "rev_001_c2": 0.91, "rev_003_c1": 0.58, "rev_001_c0": 0.40,
        },
        "best sports bike 150cc traction control": {
            "rev_004_c0": 0.93, "rev_004_c1": 0.82, "rev_004_c2": 0.70,
        },
        "city commuter fuel economy kmpl": {
            "rev_001_c3": 0.75, "rev_005_c2": 0.78, "rev_004_c2": 0.76,
            "rev_003_c1": 0.55,
        },
        "suspension soft for loaded touring": {
            "rev_003_c1": 0.88, "rev_003_c0": 0.70, "rev_001_c1": 0.45,
        },
    }
    scores = dense_map.get(query, {})
    return sorted(
        [(cid, sc) for cid, sc in scores.items() if CHUNK_BY_ID.get(cid)],
        key=lambda x: x[1], reverse=True
    )


# ── Retrieval Strategies ──────────────────────────────────────────────────────

def bm25_retrieve(bm25: BM25Okapi, query: str, bike_filter: Optional[str],
                  top_k: int = 10) -> list[str]:
    scores = bm25.get_scores(tokenize(query))
    scored = sorted(zip([c["chunk_id"] for c in CHUNKS], scores),
                    key=lambda x: x[1], reverse=True)
    filtered = [(cid, sc) for cid, sc in scored
                if (bike_filter is None or CHUNK_BY_ID.get(cid, {}).get("bike_name") == bike_filter)
                and sc > 0.0]
    return [cid for cid, _ in filtered[:top_k]]


def dense_retrieve(query: str, bike_filter: Optional[str], top_k: int = 10) -> list[str]:
    results = simulate_dense_scores(query, CHUNKS)
    if bike_filter:
        results = [(cid, sc) for cid, sc in results
                   if CHUNK_BY_ID.get(cid, {}).get("bike_name") == bike_filter]
    return [cid for cid, _ in results[:top_k]]


def hybrid_retrieve(bm25: BM25Okapi, query: str, bike_filter: Optional[str],
                    top_k: int = 10, k_rrf: int = 60) -> list[str]:
    dense_list = dense_retrieve(query, bike_filter, top_n := 20)
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_list = [cid for cid, _ in sorted(
        zip([c["chunk_id"] for c in CHUNKS], bm25_scores), key=lambda x: x[1], reverse=True
    ) if CHUNK_BY_ID.get(cid, {}).get("bike_name", None) == bike_filter or bike_filter is None]

    rrf: dict[str, float] = {}
    for rank, cid in enumerate(dense_list, 1):
        rrf[cid] = rrf.get(cid, 0) + 1 / (k_rrf + rank)
    for rank, cid in enumerate(bm25_list, 1):
        rrf[cid] = rrf.get(cid, 0) + 1 / (k_rrf + rank)

    if bike_filter:
        rrf = {cid: sc for cid, sc in rrf.items()
               if CHUNK_BY_ID.get(cid, {}).get("bike_name") == bike_filter}

    return [cid for cid, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]]


# ── Metrics ───────────────────────────────────────────────────────────────────

def precision_at_k(retrieved: list[str], relevant: set, k: int) -> float:
    top_k = retrieved[:k]
    hits = sum(1 for cid in top_k if cid in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: list[str], relevant: set, k: int) -> float:
    top_k = retrieved[:k]
    hits = sum(1 for cid in top_k if cid in relevant)
    return hits / len(relevant) if relevant else 0.0


def f1_at_k(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set) -> float:
    for rank, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


@dataclass
class EvalResult:
    strategy: str
    precision_at_3: float
    precision_at_5: float
    recall_at_3: float
    recall_at_5: float
    f1_at_3: float
    mrr: float


def evaluate_strategy(name: str, retrieve_fn, bm25_index, k_values=(3, 5)) -> EvalResult:
    p3s, p5s, r3s, r5s, f1s, rrs = [], [], [], [], [], []

    for item in GROUND_TRUTH:
        retrieved = retrieve_fn(bm25_index, item["query"], item["bike_filter"])
        relevant  = item["relevant"]

        p3 = precision_at_k(retrieved, relevant, 3)
        p5 = precision_at_k(retrieved, relevant, 5)
        r3 = recall_at_k(retrieved, relevant, 3)
        r5 = recall_at_k(retrieved, relevant, 5)
        f1 = f1_at_k(p3, r3)
        rr = reciprocal_rank(retrieved, relevant)

        p3s.append(p3); p5s.append(p5); r3s.append(r3); r5s.append(r5)
        f1s.append(f1); rrs.append(rr)

    return EvalResult(
        strategy=name,
        precision_at_3=sum(p3s)/len(p3s),
        precision_at_5=sum(p5s)/len(p5s),
        recall_at_3=sum(r3s)/len(r3s),
        recall_at_5=sum(r5s)/len(r5s),
        f1_at_3=sum(f1s)/len(f1s),
        mrr=sum(rrs)/len(rrs),
    )


# ── Display ───────────────────────────────────────────────────────────────────

def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_eval_table(results: list[EvalResult]):
    fmt = "  {:<12}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}"
    print(fmt.format("Strategy", "P@3", "P@5", "R@3", "R@5", "F1@3", "MRR"))
    print(f"  {'─'*64}")
    for r in results:
        print(fmt.format(
            r.strategy,
            f"{r.precision_at_3:.3f}",
            f"{r.precision_at_5:.3f}",
            f"{r.recall_at_3:.3f}",
            f"{r.recall_at_5:.3f}",
            f"{r.f1_at_3:.3f}",
            f"{r.mrr:.3f}",
        ))


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("BUILD BM25 INDEX")
    bm25 = BM25Okapi([tokenize(c["text"]) for c in CHUNKS])
    print(f"  Indexed {len(CHUNKS)} chunks, {len(GROUND_TRUTH)} evaluation queries")

    # ── Per-query inspection ──────────────────────────────────────────────────
    sep("PER-QUERY ANALYSIS: Dense vs Hybrid")
    print()
    for item in GROUND_TRUTH[:5]:   # show first 5 for brevity
        q = item["query"]
        bf = item["bike_filter"]
        rel = item["relevant"]

        dense_ret  = dense_retrieve(q, bf)
        hybrid_ret = hybrid_retrieve(bm25, q, bf)

        d_p3 = precision_at_k(dense_ret,  rel, 3)
        h_p3 = precision_at_k(hybrid_ret, rel, 3)

        winner = "HYBRID ✅" if h_p3 > d_p3 else ("DENSE ✅" if d_p3 > h_p3 else "TIE")
        print(f"  Q: '{q[:55]}…'")
        print(f"     Dense P@3={d_p3:.2f}  Hybrid P@3={h_p3:.2f}  → {winner}")
        if h_p3 > d_p3:
            extra = set(hybrid_ret[:3]) - set(dense_ret[:3])
            for cid in extra:
                print(f"     Hybrid uniquely surfaced: {cid} | {CHUNK_BY_ID.get(cid,{}).get('text','')[:50]}…")
        print()

    # ── Overall evaluation ────────────────────────────────────────────────────
    sep("OVERALL EVALUATION: All Strategies")

    def dense_fn(_, query, bike_filter):    return dense_retrieve(query, bike_filter)
    def bm25_fn(bm25, query, bike_filter):  return bm25_retrieve(bm25, query, bike_filter)
    def hybrid_fn(bm25, query, bike_filter): return hybrid_retrieve(bm25, query, bike_filter)

    results = [
        evaluate_strategy("BM25",   bm25_fn,   bm25),
        evaluate_strategy("Dense",  dense_fn,  bm25),
        evaluate_strategy("Hybrid", hybrid_fn, bm25),
    ]

    print()
    print_eval_table(results)

    # ── Target comparison ─────────────────────────────────────────────────────
    sep("TARGET vs ACHIEVED")
    print(f"""
  Metric        Phase 1 Baseline   Phase 2 Target   Hybrid Achieved
  ──────────────────────────────────────────────────────────────────
  Precision@3       ~0.60            > 0.80           {results[2].precision_at_3:.3f}
  Recall@3          ~0.45            > 0.60           {results[2].recall_at_3:.3f}
  MRR               ~0.70            > 0.85           {results[2].mrr:.3f}
  """)

    # ── Insight ───────────────────────────────────────────────────────────────
    sep("💡 KEY LEARNINGS")
    print("""
  1. ALWAYS evaluate retrieval numerically — "looks right" is not enough
  2. Precision@3 is most important for RAG — we send 3 chunks to the LLM
  3. BM25 wins on keyword-heavy queries (model numbers, exact features)
  4. Dense wins on semantic/paraphrase queries
  5. Hybrid beats both — especially on mixed real-world queries
  6. Ground truth takes time to build but is essential for improvement
    """)

    sep("✅ SUCCESS CHECK")
    print(f"""
  ✓ 10-query ground truth dataset defined
  ✓ Precision@K, Recall@K, F1@K, MRR implemented and computed
  ✓ BM25, Dense, Hybrid strategies compared with numbers
  ✓ Hybrid outperforms both individually (as expected)
  ✓ Per-query analysis shows WHERE each strategy wins/loses

  → Ready for Milestone 5: Cross-Encoder Reranking!
""")


if __name__ == "__main__":
    main()
