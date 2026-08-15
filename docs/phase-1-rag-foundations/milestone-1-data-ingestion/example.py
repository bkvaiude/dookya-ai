"""
Milestone 1 — Data Ingestion
=============================
GOAL: Load bike review data from JSON and understand its structure.

Prerequisites:
    ✅ None — pure Python, no services needed.

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-1-data-ingestion/example.py
"""

import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Step 1: Define our sample data (in real app this comes from a .json file)
# ---------------------------------------------------------------------------

BIKE_DATA = {
    "bikes": [
        {
            "id": "bike_001",
            "name": "Royal Enfield Hunter 350",
            "category": "retro",
            "brand": "Royal Enfield",
            "price_inr": 149000,
            "engine_cc": 349,
            "mileage_kmpl": 36,
            "reviews": [
                {
                    "review_id": "rev_001",
                    "reviewer": "Arjun Mehta",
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
                    "pros": ["great looks", "low maintenance", "easy handling"],
                    "cons": ["vibrations at highway speed", "seat comfort", "heat shield rattle"],
                },
                {
                    "review_id": "rev_002",
                    "reviewer": "Priya Sharma",
                    "rating": 4,
                    "use_case": "city",
                    "ownership_months": 4,
                    "text": (
                        "Perfect city commuter! The low seat height is great for shorter riders. "
                        "Service centers are available everywhere. "
                        "One issue — the instrument cluster is too basic. "
                        "No Bluetooth or turn-by-turn navigation. "
                        "Also, the headlight illumination could be better for night rides. "
                        "Overall happy with the purchase for daily office commute."
                    ),
                    "pros": ["low seat height", "service network", "city handling"],
                    "cons": ["basic instrument cluster", "no navigation", "average headlight"],
                },
                {
                    "review_id": "rev_003",
                    "reviewer": "Ravi Kumar",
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
                    "pros": ["city performance", "retro styling"],
                    "cons": [
                        "poor highway performance",
                        "vibrations",
                        "small fuel tank",
                        "soft suspension",
                        "oil leak issue",
                    ],
                },
            ],
        },
        {
            "id": "bike_002",
            "name": "Yamaha R15 V4",
            "category": "sports",
            "brand": "Yamaha",
            "price_inr": 181000,
            "engine_cc": 155,
            "mileage_kmpl": 45,
            "reviews": [
                {
                    "review_id": "rev_004",
                    "reviewer": "Karthik Nair",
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
                    "pros": [
                        "traction control",
                        "slipper clutch",
                        "VVA technology",
                        "sharp handling",
                        "fuel efficiency",
                    ],
                    "cons": ["aggressive riding position", "hard seat"],
                },
                {
                    "review_id": "rev_005",
                    "reviewer": "Meera Iyer",
                    "rating": 3,
                    "use_case": "city",
                    "ownership_months": 10,
                    "text": (
                        "Looks fantastic but not practical for daily city use. "
                        "The full-fairing makes lane filtering in traffic very difficult. "
                        "Service cost is higher than expected. "
                        "The rear tyre wears out fast if you ride spiritedly. "
                        "Pillion seat is almost non-existent — don't plan on carrying passengers. "
                        "Would recommend only if you ride for fun on weekends."
                    ),
                    "pros": ["aggressive looks", "sports performance"],
                    "cons": [
                        "not practical for city",
                        "high service cost",
                        "tyre wear",
                        "poor pillion comfort",
                    ],
                },
            ],
        },
    ]
}


# ---------------------------------------------------------------------------
# Step 2: Functions to load and inspect data
# ---------------------------------------------------------------------------


def load_data(data: dict) -> dict:
    """Load and return the bike data (in production this would read from a file)."""
    return data


def get_all_bikes(data: dict) -> list:
    """Return list of all bikes (without their reviews)."""
    return [
        {k: v for k, v in bike.items() if k != "reviews"}
        for bike in data["bikes"]
    ]


def get_all_reviews(data: dict) -> list:
    """
    Flatten all reviews from all bikes into a single list.
    Each review gets the bike name and id added as metadata.
    This is what we will feed into the RAG pipeline.
    """
    all_reviews = []
    for bike in data["bikes"]:
        for review in bike["reviews"]:
            # 🔑 KEY INSIGHT: We enrich each review with bike metadata.
            # This is called "metadata enrichment" — very important for filtering later.
            enriched_review = {
                **review,
                "bike_id": bike["id"],
                "bike_name": bike["name"],
                "bike_category": bike["category"],
                "bike_brand": bike["brand"],
            }
            all_reviews.append(enriched_review)
    return all_reviews


def filter_reviews_by_bike(reviews: list, bike_name: str) -> list:
    """Filter reviews for a specific bike (case-insensitive partial match)."""
    bike_name_lower = bike_name.lower()
    return [r for r in reviews if bike_name_lower in r["bike_name"].lower()]


def print_separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Step 3: Run the exploration
# ---------------------------------------------------------------------------


def main():
    # Load data
    data = load_data(BIKE_DATA)

    # --- Bikes Overview ---
    print_separator("ALL BIKES")
    bikes = get_all_bikes(data)
    print(f"Total bikes in database: {len(bikes)}\n")
    for bike in bikes:
        print(f"  🏍️  {bike['name']}")
        print(f"     Category : {bike['category']}")
        print(f"     Price    : ₹{bike['price_inr']:,}")
        print(f"     Engine   : {bike['engine_cc']}cc")
        print(f"     Mileage  : {bike['mileage_kmpl']} kmpl")
        print()

    # --- All Reviews ---
    print_separator("ALL REVIEWS (FLATTENED)")
    all_reviews = get_all_reviews(data)
    print(f"Total reviews: {len(all_reviews)}\n")

    for review in all_reviews:
        stars = "⭐" * review["rating"]
        print(f"  [{review['bike_name']}] {review['reviewer']} — {stars}")
        print(f"  Use case: {review['use_case']} | Owned: {review['ownership_months']} months")
        print(f"  Review: {review['text'][:80]}...")
        print()

    # --- Filter Example ---
    print_separator("FILTER: Hunter 350 Reviews Only")
    hunter_reviews = filter_reviews_by_bike(all_reviews, "Hunter 350")
    print(f"Found {len(hunter_reviews)} reviews for Hunter 350\n")

    for review in hunter_reviews:
        print(f"  Reviewer  : {review['reviewer']}")
        print(f"  Rating    : {'⭐' * review['rating']}")
        print(f"  Use Case  : {review['use_case']}")
        print(f"  Cons      : {', '.join(review['cons'])}")
        print()

    # --- Sample enriched review (what RAG will use) ---
    print_separator("SAMPLE ENRICHED REVIEW (RAG Input Format)")
    sample = all_reviews[0]
    print(json.dumps(sample, indent=2))

    # --- Summary ---
    print_separator("✅ SUCCESS CHECK")
    print(f"  ✓ Loaded {len(bikes)} bikes")
    print(f"  ✓ Loaded {len(all_reviews)} reviews")
    print(f"  ✓ Each review has bike metadata attached")
    print(f"  ✓ Can filter by bike name")
    print(f"\n  → Ready for Milestone 2: Chunking!")


if __name__ == "__main__":
    main()
