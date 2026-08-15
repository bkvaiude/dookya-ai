"""
Milestone 2 — Chunking
========================
GOAL: Split long bike reviews into smaller, meaningful chunks
      that can be embedded and retrieved precisely.

Prerequisites:
    ✅ None — pure Python, no services needed.

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-2-chunking/example.py
"""

import re
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Step 1: Data (re-using from Milestone 1 — now we add chunking on top)
# ---------------------------------------------------------------------------

SAMPLE_REVIEWS = [
    {
        "review_id": "rev_001",
        "reviewer": "Arjun Mehta",
        "bike_id": "bike_001",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "rating": 3,
        "use_case": "city",
        "ownership_months": 8,
        "text": (
            "The Hunter 350 looks amazing and turns heads everywhere. "
            "However, I've noticed significant vibrations above 80 kmph on the highway. "
            "The single-channel ABS sometimes feels inadequate during emergency braking. "
            "The seat becomes uncomfortable after 2 hours of riding — needs a better cushion. "
            "Mileage is around 32 kmpl in city traffic, which is decent. "
            "Build quality feels premium except for the heat shield which rattles after 6 months."
        ),
    },
    {
        "review_id": "rev_003",
        "reviewer": "Ravi Kumar",
        "bike_id": "bike_001",
        "bike_name": "Royal Enfield Hunter 350",
        "bike_category": "retro",
        "rating": 2,
        "use_case": "highway",
        "ownership_months": 12,
        "text": (
            "Disappointed with long-distance touring performance. "
            "At 90-100 kmph the engine struggles and vibrations get intense. "
            "Fuel tank is small — you need to stop every 200km. "
            "The suspension is too soft for loaded touring with luggage. "
            "Had one warranty issue — engine oil leak at 8000km. "
            "Dealer resolved it but took 10 days. "
            "Would not recommend for highway touring."
        ),
    },
    {
        "review_id": "rev_004",
        "reviewer": "Karthik Nair",
        "bike_id": "bike_002",
        "bike_name": "Yamaha R15 V4",
        "bike_category": "sports",
        "rating": 5,
        "use_case": "sports",
        "ownership_months": 6,
        "text": (
            "Best 150cc sports bike in India — period. "
            "The traction control and slipper clutch are features you don't expect at this price. "
            "VVA (Variable Valve Actuation) makes the power delivery smooth at low RPM and exciting at high RPM. "
            "Handling is razor-sharp — perfect for weekend track days. "
            "Fuel efficiency is excellent — I get 42 kmpl in mixed riding. "
            "Only complaint: the riding position is too aggressive for daily commuting."
        ),
    },
]


# ---------------------------------------------------------------------------
# Step 2: Define the Chunk data structure
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """
    A chunk is a piece of text + all metadata needed to:
    - Embed it (text)
    - Filter it (bike_name, rating, use_case)
    - Display it (reviewer, review_id)
    - Track it (chunk_id, chunk_index)
    """

    chunk_id: str          # Unique identifier: "rev_001_chunk_0"
    chunk_index: int       # Position within the original review (0, 1, 2...)
    text: str              # The actual content to embed

    # Review metadata
    review_id: str
    reviewer: str
    rating: int
    use_case: str
    ownership_months: int

    # Bike metadata
    bike_id: str
    bike_name: str
    bike_category: str


# ---------------------------------------------------------------------------
# Step 3: Chunking strategies
# ---------------------------------------------------------------------------


def split_into_sentences(text: str) -> List[str]:
    """
    Split text at sentence boundaries.
    Uses regex to split on period/exclamation/question mark followed by space.
    """
    # Split on . ! ? followed by space or end
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    # Remove empty strings
    return [s.strip() for s in sentences if s.strip()]


def chunk_by_sentences(
    review: dict,
    sentences_per_chunk: int = 2,
    overlap: int = 1,
) -> List[Chunk]:
    """
    Strategy: Sliding window over sentences.

    sentences_per_chunk: How many sentences per chunk (window size)
    overlap: How many sentences to share between adjacent chunks

    Example with sentences_per_chunk=2, overlap=1:
        Sentences: [S1, S2, S3, S4]
        Chunks:    [S1,S2], [S2,S3], [S3,S4]
    """
    sentences = split_into_sentences(review["text"])
    chunks = []

    step = sentences_per_chunk - overlap  # How many sentences to advance each step
    if step < 1:
        step = 1

    i = 0
    chunk_index = 0
    while i < len(sentences):
        window = sentences[i : i + sentences_per_chunk]
        chunk_text = " ".join(window)

        chunk = Chunk(
            chunk_id=f"{review['review_id']}_chunk_{chunk_index}",
            chunk_index=chunk_index,
            text=chunk_text,
            review_id=review["review_id"],
            reviewer=review["reviewer"],
            rating=review["rating"],
            use_case=review["use_case"],
            ownership_months=review["ownership_months"],
            bike_id=review["bike_id"],
            bike_name=review["bike_name"],
            bike_category=review["bike_category"],
        )
        chunks.append(chunk)

        i += step
        chunk_index += 1

    return chunks


def chunk_all_reviews(reviews: list, sentences_per_chunk: int = 2, overlap: int = 1) -> List[Chunk]:
    """Chunk every review in the dataset."""
    all_chunks = []
    for review in reviews:
        review_chunks = chunk_by_sentences(review, sentences_per_chunk, overlap)
        all_chunks.extend(review_chunks)
    return all_chunks


# ---------------------------------------------------------------------------
# Step 4: Inspect and compare chunking strategies
# ---------------------------------------------------------------------------


def count_words(text: str) -> int:
    return len(text.split())


def print_separator(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def compare_strategies(review: dict):
    """Show the same review chunked with different strategies side-by-side."""
    print(f"\n  📄 REVIEW: {review['reviewer']} on {review['bike_name']}")
    print(f"  Original text ({count_words(review['text'])} words):")
    print(f"  {review['text'][:100]}...\n")

    for window, overlap in [(1, 0), (2, 1), (3, 1)]:
        chunks = chunk_by_sentences(review, sentences_per_chunk=window, overlap=overlap)
        label = f"window={window}, overlap={overlap}"
        print(f"  Strategy [{label}]: {len(chunks)} chunks")
        for c in chunks:
            print(f"    chunk_{c.chunk_index}: ({count_words(c.text)} words) {c.text[:60]}...")
        print()


def main():
    # --- Show chunking strategies comparison ---
    print_separator("CHUNKING STRATEGIES COMPARISON")
    compare_strategies(SAMPLE_REVIEWS[0])

    # --- Chunk all reviews with our chosen strategy ---
    print_separator("CHUNK ALL REVIEWS (window=2, overlap=1)")
    all_chunks = chunk_all_reviews(SAMPLE_REVIEWS, sentences_per_chunk=2, overlap=1)
    print(f"Total reviews: {len(SAMPLE_REVIEWS)}")
    print(f"Total chunks:  {len(all_chunks)}")

    # --- Print all chunks for one bike ---
    print_separator("ALL CHUNKS: Hunter 350 (what RAG will search through)")
    hunter_chunks = [c for c in all_chunks if "Hunter" in c.bike_name]
    print(f"Hunter 350 chunks: {len(hunter_chunks)}\n")

    for chunk in hunter_chunks:
        print(f"  [{chunk.chunk_id}]")
        print(f"  Reviewer  : {chunk.reviewer} ({'⭐' * chunk.rating})")
        print(f"  Use Case  : {chunk.use_case}")
        print(f"  Text      : {chunk.text}")
        print()

    # --- Simulate a RAG retrieval scenario ---
    print_separator("SIMULATION: Searching for 'vibration complaints'")
    keyword = "vibration"
    matching = [c for c in all_chunks if keyword.lower() in c.text.lower()]
    print(f"Chunks containing '{keyword}': {len(matching)}\n")
    for c in matching:
        print(f"  Bike: {c.bike_name} | Reviewer: {c.reviewer}")
        print(f"  → {c.text}")
        print()

    # --- Final chunk structure (what goes to Qdrant) ---
    print_separator("SAMPLE CHUNK STRUCTURE (Qdrant payload format)")
    sample_chunk = all_chunks[0]
    import dataclasses
    print("  chunk_id   :", sample_chunk.chunk_id)
    print("  text       :", sample_chunk.text)
    print("  bike_name  :", sample_chunk.bike_name)
    print("  reviewer   :", sample_chunk.reviewer)
    print("  rating     :", sample_chunk.rating)
    print("  use_case   :", sample_chunk.use_case)
    print("  chunk_index:", sample_chunk.chunk_index)

    # --- Success ---
    print_separator("✅ SUCCESS CHECK")
    word_counts = [count_words(c.text) for c in all_chunks]
    print(f"  ✓ {len(SAMPLE_REVIEWS)} reviews → {len(all_chunks)} chunks")
    print(f"  ✓ Average chunk size: {sum(word_counts)//len(word_counts)} words")
    print(f"  ✓ Min chunk: {min(word_counts)} words | Max chunk: {max(word_counts)} words")
    print(f"  ✓ Every chunk has bike metadata attached")
    print(f"\n  → Ready for Milestone 3: Embeddings!")


if __name__ == "__main__":
    main()
