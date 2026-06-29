"""
shared/constants.py
====================
Shared configuration and constants used by all Phase 4 milestones.
Single source of truth — change once, applies everywhere.

Lessons applied:
  - query_points() everywhere (not deprecated search())
  - normalize_embeddings=True always
  - score_threshold default 0.5 (Phase 2 sweet spot)
  - Bike name normalization (Phase 3 lesson)
  - bike_name always in context text (Phase 1 lesson)
"""

# ── Service config ─────────────────────────────────────────────────────────────
QDRANT_URL       = "http://localhost:6333"
COLLECTION_NAME  = "bike_reviews"
EMBED_MODEL      = "BAAI/bge-m3"
LLM_MODEL        = "qwen3:8b"
OLLAMA_URL       = "http://localhost:11434"

# ── Retrieval defaults (Phase 2 sweet spots) ────────────────────────────────────
DEFAULT_TOP_K         = 5
DEFAULT_SCORE_THRESHOLD = 0.5   # Phase 2 evaluation showed 0.4-0.7 is the range
DEFAULT_RRF_K         = 60      # Standard RRF smoothing constant

# ── LLM call defaults ─────────────────────────────────────────────────────────
ROUTER_TEMPERATURE    = 0       # Phase 3: deterministic for decisions
ANSWER_TEMPERATURE    = 0.3     # Phase 3: slightly creative for answers

# ── Bike name normalization map ────────────────────────────────────────────────
# Lesson from Phase 3: LLM says "hunter 350", Qdrant needs "Royal Enfield Hunter 350"
BIKE_NAME_MAP: dict[str, str] = {
    # Hunter 350
    "hunter 350"                  : "Royal Enfield Hunter 350",
    "hunter"                      : "Royal Enfield Hunter 350",
    "royal enfield hunter"        : "Royal Enfield Hunter 350",
    "royal enfield hunter 350"    : "Royal Enfield Hunter 350",
    "re hunter"                   : "Royal Enfield Hunter 350",
    # R15
    "r15"                         : "Yamaha R15 V4",
    "r15 v4"                      : "Yamaha R15 V4",
    "yamaha r15"                  : "Yamaha R15 V4",
    "yamaha r15 v4"               : "Yamaha R15 V4",
    # Apache RTR 160
    "apache rtr 160"              : "TVS Apache RTR 160 4V",
    "rtr 160 4v"                  : "TVS Apache RTR 160 4V",
    "rtr 160"                     : "TVS Apache RTR 160 4V",
    "tvs apache"                  : "TVS Apache RTR 160 4V",
    "tvs apache rtr 160"          : "TVS Apache RTR 160 4V",
    # Apache RTR 310
    "apache rtr 310"              : "TVS Apache RTR 310",
    "rtr 310"                     : "TVS Apache RTR 310",
    "tvs apache rtr 310"          : "TVS Apache RTR 310",
}

def normalize_bike(raw: str | None) -> str | None:
    """
    Normalize a bike name from LLM output to exact Qdrant payload string.
    Returns None if input is None. Falls back to original if no match found.
    """
    if not raw:
        return raw
    cleaned = raw.lower().strip()
    if cleaned in BIKE_NAME_MAP:
        return BIKE_NAME_MAP[cleaned]
    # Partial match
    for key, full_name in BIKE_NAME_MAP.items():
        if key in cleaned:
            return full_name
    return raw  # Return as-is — might still work if user typed exact name


# ── Intent types (Phase 4 introduces explicit intent, not just tool names) ─────
class IntentType:
    REVIEW_SEARCH  = "review_search"     # "What do owners say about X?"
    COMPARISON     = "comparison"        # "Compare X vs Y"
    RECOMMENDATION = "recommendation"    # "Best bike under 2L"
    MULTI_STEP     = "multi_step"        # "Compare X and Y, then recommend for city"
    SPEC_LOOKUP    = "spec_lookup"       # "What is the engine size of X?"
    UNKNOWN        = "unknown"           # Fallback

    ALL = [REVIEW_SEARCH, COMPARISON, RECOMMENDATION, MULTI_STEP, SPEC_LOOKUP]


# ── Product catalog (simulates PostgreSQL — in production comes from DB) ────────
PRODUCT_CATALOG = [
    {
        "name"     : "Yamaha R15 V4",
        "price"    : 181000,
        "engine"   : "155cc",
        "category" : "sports",
        "mileage"  : "45 kmpl",
        "rating"   : 4.5,
        "use_cases": ["sports", "city"],
        "features" : ["VVA", "Traction Control", "Slipper Clutch", "Full Fairing"],
    },
    {
        "name"     : "TVS Apache RTR 160 4V",
        "price"    : 135000,
        "engine"   : "159cc",
        "category" : "sports",
        "mileage"  : "45 kmpl",
        "rating"   : 4.2,
        "use_cases": ["city", "sports"],
        "features" : ["Dual-Channel ABS", "Race Suspension", "LED Lights"],
    },
    {
        "name"     : "TVS Apache RTR 310",
        "price"    : 243000,
        "engine"   : "312cc",
        "category" : "sports",
        "mileage"  : "30 kmpl",
        "rating"   : 4.3,
        "use_cases": ["sports", "highway"],
        "features" : ["Cornering ABS", "TFT", "Bi-directional QS", "Ride-by-Wire"],
    },
    {
        "name"     : "Royal Enfield Hunter 350",
        "price"    : 149000,
        "engine"   : "349cc",
        "category" : "retro",
        "mileage"  : "36 kmpl",
        "rating"   : 3.5,
        "use_cases": ["city", "retro"],
        "features" : ["Retro Design", "Low Seat Height", "Smooth Torque"],
    },
]
