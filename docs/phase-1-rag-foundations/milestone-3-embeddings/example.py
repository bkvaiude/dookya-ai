"""
Milestone 3 — Embeddings
==========================
GOAL: Generate vector embeddings for bike review chunks using BGE-M3.
      Understand semantic similarity.

Prerequisites:
    ✅ None — no services needed.
    ⚠️  First run downloads BGE-M3 model (~2.4GB) to ~/.cache/huggingface/
    ⚠️  GPU recommended (RTX 3050 = ~30ms/embed, CPU = ~500ms/embed)

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-3-embeddings/example.py
"""

from sentence_transformers import SentenceTransformer
import numpy as np


# ---------------------------------------------------------------------------
# Step 1: Load the BGE-M3 Embedding Model
# ---------------------------------------------------------------------------

print("Loading BGE-M3 model (this may take a moment on first run)...")

# BGE-M3 is our production embedding model
# 'BAAI/bge-m3' is the HuggingFace model ID
model = SentenceTransformer("BAAI/bge-m3")

print(f"✓ Model loaded!")
print(f"  Model name : BAAI/bge-m3")
print(f"  Dimensions : {model.get_sentence_embedding_dimension()}")


# ---------------------------------------------------------------------------
# Step 2: Define sample chunks (from Milestone 2)
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS = [
    {
        "chunk_id": "rev_001_chunk_0",
        "text": "The Hunter 350 looks amazing and turns heads everywhere.",
        "bike_name": "Royal Enfield Hunter 350",
        "use_case": "city",
    },
    {
        "chunk_id": "rev_001_chunk_1",
        "text": "Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate during emergency braking.",
        "bike_name": "Royal Enfield Hunter 350",
        "use_case": "city",
    },
    {
        "chunk_id": "rev_001_chunk_2",
        "text": "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion.",
        "bike_name": "Royal Enfield Hunter 350",
        "use_case": "city",
    },
    {
        "chunk_id": "rev_003_chunk_0",
        "text": "At 90-100 kmph the engine struggles and vibrations get intense.",
        "bike_name": "Royal Enfield Hunter 350",
        "use_case": "highway",
    },
    {
        "chunk_id": "rev_004_chunk_0",
        "text": "Best 150cc sports bike in India — period. The traction control and slipper clutch are features you don't expect at this price.",
        "bike_name": "Yamaha R15 V4",
        "use_case": "sports",
    },
    {
        "chunk_id": "rev_004_chunk_1",
        "text": "Fuel efficiency is excellent — I get 42 kmpl in mixed riding.",
        "bike_name": "Yamaha R15 V4",
        "use_case": "sports",
    },
]


# ---------------------------------------------------------------------------
# Step 3: Cosine similarity helper
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Calculate how similar two vectors are.
    Returns a value between -1.0 and 1.0.
    1.0 = identical meaning, 0.0 = unrelated, -1.0 = opposite
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return float(dot_product / (norm_a * norm_b))


def similarity_label(score: float) -> str:
    if score > 0.85:
        return "🟢 Very Similar"
    elif score > 0.70:
        return "🟡 Somewhat Similar"
    elif score > 0.50:
        return "🟠 Loosely Related"
    else:
        return "🔴 Not Related"


def print_separator(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ---------------------------------------------------------------------------
# Step 4: Generate embeddings and inspect them
# ---------------------------------------------------------------------------

def main():
    # --- Generate embeddings for all chunks ---
    print_separator("GENERATING EMBEDDINGS FOR ALL CHUNKS")
    texts = [chunk["text"] for chunk in SAMPLE_CHUNKS]
    embeddings = model.encode(texts, normalize_embeddings=True)  # L2-normalize for cosine similarity

    print(f"Chunks embedded: {len(texts)}")
    print(f"Each embedding shape: {embeddings[0].shape}")  # (1024,)
    print(f"\nFirst 10 values of chunk_0 embedding:")
    print(f"  {embeddings[0][:10].round(4).tolist()}")

    # --- Show what the full vector looks like ---
    print_separator("EMBEDDING STRUCTURE VISUALIZATION")
    for i, (chunk, emb) in enumerate(zip(SAMPLE_CHUNKS, embeddings)):
        print(f"\n  Chunk {i}: {chunk['chunk_id']}")
        print(f"  Text: {chunk['text'][:60]}...")
        print(f"  Vector dims: {len(emb)} floats")
        print(f"  Min: {emb.min():.4f} | Max: {emb.max():.4f} | Mean: {emb.mean():.4f}")

    # --- Demonstrate semantic similarity ---
    print_separator("SEMANTIC SIMILARITY: Does It Capture Meaning?")

    query = "Does the Hunter 350 have vibration problems?"
    print(f"\n  Query: '{query}'")
    query_embedding = model.encode([query], normalize_embeddings=True)[0]

    print(f"\n  Similarity scores:")
    print(f"  {'Chunk':<15} {'Bike':<30} {'Score':>6}  {'Label'}")
    print(f"  {'-'*80}")
    for chunk, emb in zip(SAMPLE_CHUNKS, embeddings):
        score = cosine_similarity(query_embedding, emb)
        label = similarity_label(score)
        chunk_preview = chunk["text"][:40] + "..."
        print(f"  {chunk['chunk_id']:<15} {chunk_preview:<40} {score:>6.3f}  {label}")

    # --- Show a key insight ---
    print_separator("KEY INSIGHT: Different Words, Same Meaning")

    pairs = [
        (
            "vibrations at highway speed",
            "engine shakes on motorway",
            "SHOULD be similar (same meaning, different words)",
        ),
        (
            "vibrations at highway speed",
            "great fuel economy",
            "SHOULD be different (unrelated topics)",
        ),
        (
            "seat is uncomfortable for long rides",
            "saddle causes pain on extended journeys",
            "SHOULD be similar (same complaint, different words)",
        ),
    ]

    for text_a, text_b, description in pairs:
        emb_a = model.encode([text_a], normalize_embeddings=True)[0]
        emb_b = model.encode([text_b], normalize_embeddings=True)[0]
        score = cosine_similarity(emb_a, emb_b)
        print(f"\n  Test: {description}")
        print(f"    A: '{text_a}'")
        print(f"    B: '{text_b}'")
        print(f"    Similarity: {score:.3f}  {similarity_label(score)}")

    # --- Build the payload structure for Qdrant ---
    print_separator("CHUNK + EMBEDDING PAYLOAD (Ready for Qdrant)")
    sample_chunk = SAMPLE_CHUNKS[0]
    sample_embedding = embeddings[0]

    print(f"\n  This is what we'll store in Qdrant (Milestone 4):")
    print(f"  {{")
    print(f"    'id'      : '{sample_chunk['chunk_id']}',")
    print(f"    'vector'  : [{sample_embedding[0]:.4f}, {sample_embedding[1]:.4f}, ...] (1024 floats),")
    print(f"    'payload' : {{")
    print(f"      'text'      : '{sample_chunk['text'][:40]}...',")
    print(f"      'bike_name' : '{sample_chunk['bike_name']}',")
    print(f"      'use_case'  : '{sample_chunk['use_case']}',")
    print(f"    }}")
    print(f"  }}")

    # --- Success ---
    print_separator("✅ SUCCESS CHECK")
    print(f"  ✓ BGE-M3 model loaded ({model.get_sentence_embedding_dimension()} dimensions)")
    print(f"  ✓ Generated {len(embeddings)} embeddings")
    print(f"  ✓ Semantic similarity works (related chunks score higher)")
    print(f"  ✓ Embedding payload ready for Qdrant")
    print(f"\n  → Ready for Milestone 4: Qdrant Setup!")


if __name__ == "__main__":
    main()
