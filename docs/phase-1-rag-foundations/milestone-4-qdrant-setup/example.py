"""
Milestone 4 — Qdrant Setup
============================
GOAL: Connect to Qdrant, create a collection, and store embedded bike review chunks.

Prerequisites:
    1. Start Qdrant:  docker start qdrant
       (First time: docker run -d --name qdrant -p 6333:6333 qdrant/qdrant)
    2. Verify:        curl http://localhost:6333/collections
    ✔ All packages already installed in pipenv

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-4-qdrant-setup/example.py

After running, visit: http://localhost:6333/dashboard to see your data!
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    CollectionInfo,
)
from sentence_transformers import SentenceTransformer
import uuid

# ---------------------------------------------------------------------------
# Step 1: Configuration
# ---------------------------------------------------------------------------

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "bike_reviews"
EMBEDDING_DIM = 1024  # BGE-M3 output dimension
EMBEDDING_MODEL = "BAAI/bge-m3"


# ---------------------------------------------------------------------------
# Step 2: Sample Data (from Milestones 1+2)
# ---------------------------------------------------------------------------

CHUNKS = [
    # Hunter 350 — Review 1 (Arjun)
    {
        "chunk_id": "rev_001_chunk_0",
        "text": "The Hunter 350 looks amazing and turns heads everywhere.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Arjun Mehta",
        "rating": 3,
        "use_case": "city",
    },
    {
        "chunk_id": "rev_001_chunk_1",
        "text": "Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate during emergency braking.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Arjun Mehta",
        "rating": 3,
        "use_case": "city",
    },
    {
        "chunk_id": "rev_001_chunk_2",
        "text": "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Arjun Mehta",
        "rating": 3,
        "use_case": "city",
    },
    {
        "chunk_id": "rev_001_chunk_3",
        "text": "Mileage is around 32 kmpl in city traffic, which is decent. Build quality feels premium except for the heat shield which rattles after 6 months.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Arjun Mehta",
        "rating": 3,
        "use_case": "city",
    },
    # Hunter 350 — Review 2 (Ravi)
    {
        "chunk_id": "rev_003_chunk_0",
        "text": "Disappointed with long-distance touring performance. At 90-100 kmph the engine struggles and vibrations get intense.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Ravi Kumar",
        "rating": 2,
        "use_case": "highway",
    },
    {
        "chunk_id": "rev_003_chunk_1",
        "text": "Fuel tank is small — you need to stop every 200km. The suspension is too soft for loaded touring with luggage.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Ravi Kumar",
        "rating": 2,
        "use_case": "highway",
    },
    {
        "chunk_id": "rev_003_chunk_2",
        "text": "Had one warranty issue — engine oil leak at 8000km. Dealer resolved it but took 10 days. Would not recommend for highway touring.",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "reviewer": "Ravi Kumar",
        "rating": 2,
        "use_case": "highway",
    },
    # Yamaha R15 V4 — Review
    {
        "chunk_id": "rev_004_chunk_0",
        "text": "Best 150cc sports bike in India — period. The traction control and slipper clutch are features you don't expect at this price.",
        "bike_name": "Yamaha R15 V4",
        "bike_category": "sports",
        "reviewer": "Karthik Nair",
        "rating": 5,
        "use_case": "sports",
    },
    {
        "chunk_id": "rev_004_chunk_1",
        "text": "VVA (Variable Valve Actuation) makes the power delivery smooth at low RPM and exciting at high RPM. Handling is razor-sharp.",
        "bike_name": "Yamaha R15 V4",
        "bike_category": "sports",
        "reviewer": "Karthik Nair",
        "rating": 5,
        "use_case": "sports",
    },
    {
        "chunk_id": "rev_004_chunk_2",
        "text": "Fuel efficiency is excellent — I get 42 kmpl in mixed riding. Only complaint: the riding position is too aggressive for daily commuting.",
        "bike_name": "Yamaha R15 V4",
        "bike_category": "sports",
        "reviewer": "Karthik Nair",
        "rating": 5,
        "use_case": "sports",
    },
]


# ---------------------------------------------------------------------------
# Step 3: Connect to Qdrant
# ---------------------------------------------------------------------------

def connect_qdrant() -> QdrantClient:
    """Create and return a Qdrant client."""
    client = QdrantClient(url=QDRANT_URL)

    # Test connection
    collections = client.get_collections()
    print(f"✓ Connected to Qdrant at {QDRANT_URL}")
    print(f"  Existing collections: {[c.name for c in collections.collections]}")
    return client


# ---------------------------------------------------------------------------
# Step 4: Create Collection
# ---------------------------------------------------------------------------

def create_collection(client: QdrantClient, collection_name: str):
    """
    Create a Qdrant collection with the right settings for BGE-M3.
    
    VectorParams specifies:
    - size: number of dimensions (1024 for BGE-M3)
    - distance: how to measure similarity (Cosine for text embeddings)
    """
    # Check if already exists
    existing = [c.name for c in client.get_collections().collections]

    if collection_name in existing:
        print(f"  Collection '{collection_name}' already exists — deleting and recreating...")
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,     # BGE-M3 outputs 1024-dim vectors
            distance=Distance.COSINE,  # Best for normalized text embeddings
        ),
    )
    print(f"✓ Created collection: '{collection_name}'")
    print(f"  Vector size : {EMBEDDING_DIM}")
    print(f"  Distance    : Cosine")


# ---------------------------------------------------------------------------
# Step 5: Generate Embeddings and Insert Points
# ---------------------------------------------------------------------------

def embed_chunks(chunks: list, model: SentenceTransformer) -> list:
    """Generate embeddings for all chunks."""
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return embeddings


def build_points(chunks: list, embeddings) -> list:
    """
    Build Qdrant PointStruct objects.
    
    Each point has:
    - id: unique identifier (we use the chunk_id)
    - vector: the embedding
    - payload: all metadata (will be searchable and filterable)
    """
    points = []
    for chunk, embedding in zip(chunks, embeddings):
        point = PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk["chunk_id"])),  # Deterministic UUID from chunk_id
            vector=embedding.tolist(),  # Convert numpy array to Python list
            payload={
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "bike_name": chunk["bike_name"],
                "bike_category": chunk["bike_category"],
                "reviewer": chunk["reviewer"],
                "rating": chunk["rating"],
                "use_case": chunk["use_case"],
            },
        )
        points.append(point)
    return points


def insert_points(client: QdrantClient, collection_name: str, points: list):
    """Insert all points into the collection."""
    result = client.upsert(
        collection_name=collection_name,
        points=points,
    )
    print(f"✓ Inserted {len(points)} points into '{collection_name}'")
    print(f"  Operation status: {result.status}")


# ---------------------------------------------------------------------------
# Step 6: Verify insertion
# ---------------------------------------------------------------------------

def verify_collection(client: QdrantClient, collection_name: str):
    """Check the collection stats after insertion.

    Note: `vectors_count` was removed in qdrant-client >= 1.7.x.
    We use `client.count()` instead, which is always reliable.
    """
    info = client.get_collection(collection_name)

    # client.count() is the stable way to get the exact number of points
    count_result = client.count(collection_name=collection_name, exact=True)

    print(f"\n  Collection Info:")
    print(f"  Points count   : {count_result.count}")
    print(f"  Status         : {info.status}")


def print_separator(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ---------------------------------------------------------------------------
# Step 7: Main
# ---------------------------------------------------------------------------

def main():
    # --- Connect ---
    print_separator("STEP 1: CONNECT TO QDRANT")
    client = connect_qdrant()

    # --- Create collection ---
    print_separator("STEP 2: CREATE COLLECTION")
    create_collection(client, COLLECTION_NAME)

    # --- Load embedding model ---
    print_separator("STEP 3: LOAD EMBEDDING MODEL")
    print("Loading BGE-M3...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"✓ Model loaded: {EMBEDDING_MODEL}")

    # --- Embed chunks ---
    print_separator("STEP 4: GENERATE EMBEDDINGS")
    print(f"Embedding {len(CHUNKS)} chunks...")
    embeddings = embed_chunks(CHUNKS, model)
    print(f"✓ Embeddings shape: {embeddings.shape}")

    # --- Build points ---
    print_separator("STEP 5: BUILD QDRANT POINTS")
    points = build_points(CHUNKS, embeddings)
    print(f"✓ Built {len(points)} points")
    print(f"\n  Sample point structure:")
    sample = points[0]
    print(f"    id      : {sample.id}")
    print(f"    vector  : [{sample.vector[0]:.4f}, {sample.vector[1]:.4f}, ...] ({len(sample.vector)} dims)")
    print(f"    payload : {sample.payload}")

    # --- Insert ---
    print_separator("STEP 6: INSERT INTO QDRANT")
    insert_points(client, COLLECTION_NAME, points)

    # --- Verify ---
    print_separator("STEP 7: VERIFY")
    verify_collection(client, COLLECTION_NAME)
    print(f"\n  Open Qdrant Dashboard: http://localhost:6333/dashboard")
    print(f"  Navigate to: Collections → {COLLECTION_NAME}")

    # --- Success ---
    print_separator("✅ SUCCESS CHECK")
    print(f"  ✓ Connected to Qdrant")
    print(f"  ✓ Created collection 'bike_reviews'")
    print(f"  ✓ Inserted {len(points)} embedded chunks")
    print(f"  ✓ All chunks have metadata payload")
    print(f"\n  → Ready for Milestone 5: Retrieval!")


if __name__ == "__main__":
    main()
