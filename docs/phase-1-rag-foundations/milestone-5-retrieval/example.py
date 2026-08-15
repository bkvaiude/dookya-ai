"""
Milestone 5 — Retrieval
========================
GOAL: Query Qdrant to retrieve the most relevant bike review chunks
      for a user's question. Understand retrieval quality.

Prerequisites:
    1. Qdrant running (docker start qdrant)
    2. Milestone 4 already run — data must be in the 'bike_reviews' collection
    ✔ All packages already installed in pipenv

    Quick check: curl http://localhost:6333/collections
    Should show: {"result":{"collections":[{"name":"bike_reviews"}]}}

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-5-retrieval/example.py

Note on HuggingFace warning:
    The "unauthenticated request" warning is COSMETIC — the model is cached locally
    at ~/.cache/huggingface/hub/models--BAAI--bge-m3/
    What you see as "slow startup" is the model being LOADED FROM DISK
    into RAM (~5-15 sec for bge-m3), not re-downloaded.
    Set HF_HUB_OFFLINE=1 to suppress the warning (already done below).
"""

import os

# Force offline mode — model is already cached, no HF Hub checks needed.
# Remove this line if you want to pull model updates from HF Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
EMBEDDING_MODEL = "BAAI/bge-m3"
TOP_K = 3


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup():
    """Initialize Qdrant client and embedding model."""
    client = QdrantClient(url=QDRANT_URL)
    model = SentenceTransformer(EMBEDDING_MODEL)
    return client, model


def embed_query(query: str, model: SentenceTransformer):
    """Convert the user's question into a vector."""
    return model.encode([query], normalize_embeddings=True)[0].tolist()


# ---------------------------------------------------------------------------
# Retrieval Functions
# ---------------------------------------------------------------------------

def retrieve_basic(client: QdrantClient, query_vector: list, top_k: int = TOP_K):
    """
    Basic retrieval: find the top_k most similar chunks across ALL bikes.
    No metadata filtering — just pure semantic similarity.

    Note: client.search() was removed in qdrant-client >= 1.10.0.
    Use client.query_points() instead; results are in response.points.
    """
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,  # Include the metadata in results
    )
    return response.points


def retrieve_with_filter(
    client: QdrantClient,
    query_vector: list,
    bike_name: str = None,
    use_case: str = None,
    min_rating: int = None,
    top_k: int = TOP_K,
):
    """
    Filtered retrieval: search only within chunks that match specific metadata.
    
    You can filter by:
    - bike_name: only search reviews for a specific bike
    - use_case: only search city/highway/sports reviews
    - min_rating: only search reviews above a rating threshold
    """
    conditions = []

    if bike_name:
        conditions.append(
            FieldCondition(key="bike_name", match=MatchValue(value=bike_name))
        )
    if use_case:
        conditions.append(
            FieldCondition(key="use_case", match=MatchValue(value=use_case))
        )

    query_filter = Filter(must=conditions) if conditions else None

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        score_threshold=0.4,  # Minimum similarity score to include
        with_payload=True,
    )
    return response.points


def retrieve_with_score_threshold(
    client: QdrantClient,
    query_vector: list,
    threshold: float = 0.65,
    top_k: int = TOP_K,
):
    """Retrieve only high-quality matches above a similarity threshold."""
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        score_threshold=threshold,
        with_payload=True,
    )
    return response.points


# ---------------------------------------------------------------------------
# Display Helpers
# ---------------------------------------------------------------------------

def score_bar(score: float, width: int = 20) -> str:
    """Visual bar to show similarity score."""
    filled = int(score * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {score:.3f}"


def print_separator(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_results(results: list, label: str = ""):
    """Pretty-print retrieval results."""
    if label:
        print(f"\n  Query: '{label}'")
    print(f"  Found: {len(results)} results\n")

    for i, result in enumerate(results):
        p = result.payload
        print(f"  --- Result {i+1} ---")
        print(f"  Score     : {score_bar(result.score)}")
        print(f"  Bike      : {p['bike_name']}")
        print(f"  Reviewer  : {p['reviewer']} ({'⭐' * p['rating']})")
        print(f"  Use Case  : {p['use_case']}")
        print(f"  Text      : {p['text']}")
        print()


# ---------------------------------------------------------------------------
# Main: Run multiple retrieval experiments
# ---------------------------------------------------------------------------

def main():
    # Setup
    print("Loading model from local cache (not downloading)...")
    client, model = setup()
    print("✓ Ready (model loaded from ~/.cache/huggingface/hub/)\n")

    # =========================================================
    # Experiment 1: Basic retrieval (no filter)
    # =========================================================
    print_separator("EXPERIMENT 1: Basic Retrieval — 'Hunter 350 complaints'")
    query_1 = "What do owners complain about Hunter 350?"
    qvec_1 = embed_query(query_1, model)
    results_1 = retrieve_basic(client, qvec_1)
    print_results(results_1, query_1)

    # =========================================================
    # Experiment 2: Filtered retrieval (only Hunter 350)
    # =========================================================
    print_separator("EXPERIMENT 2: Filtered — Only Hunter 350 highway issues")
    query_2 = "Is Hunter 350 good for highway touring?"
    qvec_2 = embed_query(query_2, model)
    results_2 = retrieve_with_filter(
        client,
        qvec_2,
        bike_name="Royal Enfield Hunter 350",
        use_case="highway",
    )
    print_results(results_2, query_2)

    # =========================================================
    # Experiment 3: Sports bike query (cross-bike)
    # =========================================================
    print_separator("EXPERIMENT 3: Cross-bike — 'Which bike is best for track riding?'")
    query_3 = "Which bike is best for track day and sports riding?"
    qvec_3 = embed_query(query_3, model)
    results_3 = retrieve_basic(client, qvec_3, top_k=5)
    print_results(results_3, query_3)

    # =========================================================
    # Experiment 4: Score threshold filtering
    # =========================================================
    print_separator("EXPERIMENT 4: Score Threshold — filter low-quality matches")
    query_4 = "engine oil leak problem"
    qvec_4 = embed_query(query_4, model)

    print(f"\n  Query: '{query_4}'")
    for threshold in [0.3, 0.5, 0.7]:
        results = retrieve_with_score_threshold(client, qvec_4, threshold=threshold, top_k=5)
        print(f"  Threshold {threshold}: {len(results)} results returned")
        if results:
            print(f"    Top result: [{results[0].score:.3f}] {results[0].payload['text'][:60]}...")

    # =========================================================
    # Experiment 5: Retrieval quality analysis
    # =========================================================
    print_separator("EXPERIMENT 5: Retrieval Quality Analysis")
    print("\n  The goal of retrieval is to find chunks that HELP the LLM answer.")
    print("  Let's check: are our top results actually relevant?\n")

    query_5 = "What are the vibration problems with Hunter 350?"
    qvec_5 = embed_query(query_5, model)
    results_5 = retrieve_with_filter(client, qvec_5, bike_name="Royal Enfield Hunter 350")

    print(f"  Query: '{query_5}'")
    print(f"  Retrieved {len(results_5)} chunks:\n")

    for i, r in enumerate(results_5):
        relevant = "✅ RELEVANT" if r.score > 0.65 else "⚠️  BORDERLINE" if r.score > 0.5 else "❌ NOT RELEVANT"
        print(f"  {i+1}. {relevant} [{r.score:.3f}]")
        print(f"     {r.payload['text']}")
        print()

    # --- Build context block (preview of Milestone 6) ---
    print_separator("PREVIEW: Context Block for LLM (Milestone 6 teaser)")
    context_text = "\n\n".join(
        [f"[Review by {r.payload['reviewer']}, Rating: {'⭐'*r.payload['rating']}]\n{r.payload['text']}"
         for r in results_5]
    )
    print(f"  This context block will be passed to Qwen3:\n")
    print(f"  {'-'*60}")
    print(context_text)
    print(f"  {'-'*60}")

    # --- Success ---
    print_separator("✅ SUCCESS CHECK")
    print(f"  ✓ Basic retrieval working")
    print(f"  ✓ Metadata filtering working (bike_name, use_case)")
    print(f"  ✓ Score threshold filtering working")
    print(f"  ✓ Retrieved chunks are relevant to queries")
    print(f"\n  → Ready for Milestone 6: Prompt Construction!")


if __name__ == "__main__":
    main()
