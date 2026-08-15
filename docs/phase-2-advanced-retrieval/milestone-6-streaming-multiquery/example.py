"""
Milestone 6 — Streaming Responses + Multi-Query Retrieval
============================================================
GOAL:
  Part A — Stream LLM tokens in real-time so users see progress immediately
  Part B — Expand one query into multiple variants to improve recall

Prerequisites (ALL required):
    1. Qdrant running          : docker start qdrant
    2. bike_reviews in Qdrant  : Phase 1 M4 already run
    3. Ollama running          : ollama serve   (separate terminal)
    4. qwen3:8b pulled         : ollama pull qwen3:8b
    5. rank-bm25 installed     : pipenv run pip install rank-bm25
    ✔ All other packages already in pipenv

Run from the project root:
    pipenv run python docs/phase-2-advanced-retrieval/milestone-6-streaming-multiquery/example.py
"""

import re
import sys
import time
from dataclasses import dataclass, field
from typing import Generator

import ollama
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from rank_bm25 import BM25Okapi


# ── Config ────────────────────────────────────────────────────────────────────
QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
EMBED_MODEL     = "BAAI/bge-m3"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL       = "qwen3:8b"


# ── Corpus ────────────────────────────────────────────────────────────────────
CHUNKS = [
    {"chunk_id": "rev_001_c0", "bike_name": "Royal Enfield Hunter 350", "text": "The Hunter 350 looks amazing and turns heads everywhere."},
    {"chunk_id": "rev_001_c1", "bike_name": "Royal Enfield Hunter 350", "text": "Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate during emergency braking."},
    {"chunk_id": "rev_001_c2", "bike_name": "Royal Enfield Hunter 350", "text": "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion."},
    {"chunk_id": "rev_001_c3", "bike_name": "Royal Enfield Hunter 350", "text": "Mileage is around 32 kmpl in city traffic. Heat shield rattles after 6 months."},
    {"chunk_id": "rev_003_c0", "bike_name": "Royal Enfield Hunter 350", "text": "Disappointed with long-distance touring performance. At 90-100 kmph the engine struggles and vibrations get intense."},
    {"chunk_id": "rev_003_c1", "bike_name": "Royal Enfield Hunter 350", "text": "Fuel tank is small — stop every 200km. Suspension is too soft for loaded touring with luggage."},
    {"chunk_id": "rev_003_c2", "bike_name": "Royal Enfield Hunter 350", "text": "Had one warranty issue — engine oil leak at 8000km. Dealer resolved it but took 10 days."},
    {"chunk_id": "rev_005_c0", "bike_name": "TVS Apache RTR 160 4V",    "text": "TVS Apache RTR 160 4V is an excellent city performer with great throttle response."},
    {"chunk_id": "rev_005_c1", "bike_name": "TVS Apache RTR 160 4V",    "text": "The dual-channel ABS with race-tuned suspension handles city potholes very well. RTR 160 4V braking is superb."},
    {"chunk_id": "rev_005_c2", "bike_name": "TVS Apache RTR 160 4V",    "text": "Fuel efficiency is 45 kmpl in city conditions which is impressive for a sports commuter."},
    {"chunk_id": "rev_004_c0", "bike_name": "Yamaha R15 V4",             "text": "Best 150cc sports bike in India — period. Traction control and slipper clutch at this price is unbelievable."},
    {"chunk_id": "rev_004_c1", "bike_name": "Yamaha R15 V4",             "text": "VVA Variable Valve Actuation makes the power delivery smooth at low RPM and exciting at high RPM."},
    {"chunk_id": "rev_004_c2", "bike_name": "Yamaha R15 V4",             "text": "Fuel efficiency 42 kmpl in mixed riding. Only complaint: riding position too aggressive for daily commuting."},
]
CHUNK_BY_ID = {c["chunk_id"]: c for c in CHUNKS}


# ── Tokenizer ─────────────────────────────────────────────────────────────────
STOP_WORDS = {"the","a","an","is","it","its","in","on","at","to","for","of",
              "and","or","but","with","from","by","are","was","be","this",
              "that","which","i","you","my","me","we","our","not","too","very",
              "only","also","after","before","than","more","one","has","have",
              "had","do","does","did","get","got"}

def tokenize(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in clean.split() if t not in STOP_WORDS and len(t) > 1]


# ── Retrieval ─────────────────────────────────────────────────────────────────

def hybrid_retrieve(
    embed_model: SentenceTransformer,
    qdrant_client: QdrantClient,
    bm25: BM25Okapi,
    query: str,
    bike_filter: str | None = None,
    top_k: int = 10,
    rrf_k: int = 60,
) -> list[dict]:
    """Hybrid RRF retrieval — returns list of chunk dicts sorted by RRF score."""
    vec = embed_model.encode([query], normalize_embeddings=True)[0].tolist()

    filt = None
    if bike_filter:
        filt = Filter(must=[FieldCondition(key="bike_name", match=MatchValue(value=bike_filter))])

    dense_pts = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        query_filter=filt,
        limit=20,
        score_threshold=0.2,
        with_payload=True,
    ).points
    dense_ranked = [(p.payload["chunk_id"], p.score) for p in dense_pts]

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranked = sorted(
        [(c["chunk_id"], sc) for c, sc in zip(CHUNKS, bm25_scores)
         if (bike_filter is None or c["bike_name"] == bike_filter) and sc > 0],
        key=lambda x: x[1], reverse=True,
    )

    rrf: dict[str, float] = {}
    for rank, (cid, _) in enumerate(dense_ranked, 1):
        rrf[cid] = rrf.get(cid, 0) + 1 / (rrf_k + rank)
    for rank, (cid, _) in enumerate(bm25_ranked, 1):
        rrf[cid] = rrf.get(cid, 0) + 1 / (rrf_k + rank)

    top_ids = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:top_k]
    return [CHUNK_BY_ID[cid] for cid in top_ids if cid in CHUNK_BY_ID]


def deduplicate(chunks: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for c in chunks:
        if c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            unique.append(c)
    return unique


def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ════════════════════════════════════════════════════════════════════════════
# PART A — STREAMING
# ════════════════════════════════════════════════════════════════════════════

def stream_answer(prompt: str, model: str = LLM_MODEL) -> Generator[str, None, None]:
    """
    Stream tokens from Ollama as they are generated.
    Yields one token at a time.
    Also handles Qwen3's 'thinking' field — we skip internal reasoning.
    """
    stream = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    for chunk in stream:
        msg = chunk.get("message", {})
        # Skip Qwen3's internal chain-of-thought thinking field
        if msg.get("thinking"):
            continue
        token = msg.get("content", "")
        if token:
            yield token


def demo_streaming(chunks: list[dict], query: str):
    """Demonstrate streaming with a short context."""
    context = "\n\n".join(
        f"[{c['bike_name']} | chunk {c['chunk_id']}]\n{c['text']}"
        for c in chunks[:4]
    )
    prompt = f"""You are a bike expert. Answer ONLY from the owner reviews below.
REVIEWS:
{context}

QUESTION: {query}
ANSWER (be concise, 2-3 sentences):"""

    sep("PART A — STREAMING DEMO")
    print(f"\n  Query: '{query}'")
    print(f"\n  Streaming response (tokens appear as generated):")
    print(f"  {'─'*60}")
    print("  ", end="", flush=True)

    t_start = time.time()
    token_count = 0
    first_token_time = None

    for token in stream_answer(prompt):
        if first_token_time is None:
            first_token_time = time.time() - t_start
        print(token, end="", flush=True)
        token_count += 1

    total_time = time.time() - t_start
    print(f"\n  {'─'*60}")
    print(f"\n  ⏱️  Time to first token : {first_token_time:.2f}s")
    print(f"  ⏱️  Total time          : {total_time:.1f}s")
    print(f"  📊 Tokens generated    : {token_count}")
    if total_time > 0:
        print(f"  🚀 Speed               : {token_count/total_time:.1f} tok/s")


# ════════════════════════════════════════════════════════════════════════════
# PART B — MULTI-QUERY RETRIEVAL
# ════════════════════════════════════════════════════════════════════════════

def generate_query_variants(user_question: str, n: int = 3) -> list[str]:
    """
    Ask the LLM to generate N alternative phrasings of the user's question
    to improve retrieval recall.
    """
    prompt = f"""You are a search query expert for a bike review database.

Generate {n} different search queries that would retrieve relevant bike owner 
reviews to help answer the user's question. Use different words and perspectives.

User question: "{user_question}"

Output ONLY the {n} queries, one per line. No numbering, no explanation."""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.7},   # higher temp for creative variants
    )
    raw = response["message"]["content"].strip()
    # Parse lines, clean empty ones
    variants = [line.strip() for line in raw.split("\n") if line.strip()]
    return variants[:n]


def demo_multi_query(
    embed_model: SentenceTransformer,
    qdrant_client: QdrantClient,
    bm25: BM25Okapi,
    user_question: str,
    bike_filter: str | None = None,
):
    sep("PART B — MULTI-QUERY RETRIEVAL DEMO")
    print(f"\n  Original question: '{user_question}'")

    # Step 1: Single-query baseline
    print(f"\n  Step 1 — Single query baseline:")
    single_chunks = hybrid_retrieve(embed_model, qdrant_client, bm25,
                                    user_question, bike_filter, top_k=5)
    single_ids = [c["chunk_id"] for c in single_chunks]
    print(f"    Retrieved: {single_ids}")

    # Step 2: Generate query variants
    print(f"\n  Step 2 — Generating query variants via LLM…")
    t0 = time.time()
    variants = generate_query_variants(user_question, n=3)
    print(f"    Generated in {(time.time()-t0)*1000:.0f}ms")
    for i, v in enumerate(variants, 1):
        print(f"    Variant {i}: '{v}'")

    # Step 3: Retrieve for each variant
    print(f"\n  Step 3 — Retrieve for each variant + original:")
    all_queries = [user_question] + variants
    all_chunks = []
    for q in all_queries:
        retrieved = hybrid_retrieve(embed_model, qdrant_client, bm25,
                                    q, bike_filter, top_k=5)
        all_chunks.extend(retrieved)
        print(f"    '{q[:45]}…' → {len(retrieved)} chunks")

    # Step 4: Deduplicate
    print(f"\n  Step 4 — Deduplicate:")
    unique_chunks = deduplicate(all_chunks)
    print(f"    Total retrieved (with duplicates) : {len(all_chunks)}")
    print(f"    After deduplication                : {len(unique_chunks)}")

    # Step 5: New coverage
    multi_ids = [c["chunk_id"] for c in unique_chunks[:8]]
    new_finds = set(multi_ids) - set(single_ids)
    print(f"\n  Step 5 — New chunks found only via multi-query:")
    if new_finds:
        for cid in new_finds:
            chunk = CHUNK_BY_ID.get(cid, {})
            print(f"    ✅ {cid}: '{chunk.get('text','')[:65]}…'")
    else:
        print(f"    (none — single query was already comprehensive for this question)")

    return unique_chunks


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    sep("SETUP — Loading Models")
    print("Loading BGE-M3…")
    embed_model = SentenceTransformer(EMBED_MODEL)
    print("Loading cross-encoder…")
    reranker = CrossEncoder(RERANKER_MODEL)
    print("Connecting to Qdrant…")
    qdrant_client = QdrantClient(url=QDRANT_URL)
    print("Building BM25 index…")
    bm25 = BM25Okapi([tokenize(c["text"]) for c in CHUNKS])
    print("✓ All systems ready\n")

    # ── Part A: Streaming ────────────────────────────────────────────────────
    baseline_chunks = hybrid_retrieve(
        embed_model, qdrant_client, bm25,
        "What do owners complain about Hunter 350?",
        bike_filter="Royal Enfield Hunter 350",
        top_k=4,
    )
    demo_streaming(baseline_chunks, "What do owners complain about Hunter 350?")

    # ── Part B: Multi-Query ───────────────────────────────────────────────────
    multi_chunks = demo_multi_query(
        embed_model, qdrant_client, bm25,
        user_question="Is Hunter 350 suitable for everyday city use?",
        bike_filter="Royal Enfield Hunter 350",
    )

    # ── Final: The Complete Phase 2 Pipeline ─────────────────────────────────
    sep("🚀 THE COMPLETE PHASE 2 PIPELINE")
    print("""
  User: "Is Hunter 350 good for city commuting?"

  Phase 2 pipeline:
    [1] Multi-query expansion    → 4 queries total
    [2] Hybrid retrieval per q   → Dense + BM25 + RRF
    [3] Metadata filter          → bike_name + use_case
    [4] Deduplicate              → unique chunk set
    [5] Cross-encoder reranking  → true relevance order
    [6] Take top-4               → build LLM context
    [7] Streaming generation     → tokens appear immediately

  Compare to Phase 1:
    [1] Single query dense embed
    [2] Top-3 from Qdrant
    [3] Build prompt
    [4] Wait 100 seconds...
    [5] Answer appears all at once
    """)

    sep("✅ PHASE 2 COMPLETE — SUCCESS CRITERIA")
    print("""
  ✓ M1 — Metadata Filtering    : Pre-filter by bike/use_case/rating
  ✓ M2 — Sparse Search (BM25) : Keyword match for exact terms
  ✓ M3 — Hybrid Search (RRF)  : Dense + BM25 fused results
  ✓ M4 — Retrieval Evaluation : Precision@K, Recall@K, MRR measured
  ✓ M5 — Cross-Encoder Rerank : True relevance reordering
  ✓ M6 — Streaming + Multi-Q  : Real-time UX + improved recall

  Phase 2 goal ACHIEVED:
  "System consistently retrieves relevant review chunks" ✅

  → Ready for Phase 3: Tool Calling!
  → LLM will CHOOSE which retrieval strategy to use automatically
""")


if __name__ == "__main__":
    main()
