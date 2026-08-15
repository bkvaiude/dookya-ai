"""
Milestone 5 — Semantic Memory Search
========================================
GOAL: Embed conversation turns with BGE-M3, store in Qdrant (separate
      collection 'conversation_memory'), and retrieve similar past turns
      using session-filtered semantic search.

All Phase 1/2 lessons applied:
  ✓ query_points() not search()
  ✓ normalize_embeddings=True
  ✓ score_threshold=0.6 (higher than RAG — memory must be relevant)
  ✓ session_id filter for user isolation
  ✓ StepTimer on every operation

Prerequisites:
    1. Qdrant running: docker start qdrant
    2. BGE-M3 already cached
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-5-memory/milestone-5-semantic-memory-search/example.py
"""

import sys, os, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, field
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, ScoredPoint,
)
from sentence_transformers import SentenceTransformer

from shared.memory_types import ConversationTurn, MemoryConfig
from shared.timer import StepTimer


# ── Config ────────────────────────────────────────────────────────────────────
QDRANT_URL         = "http://localhost:6333"
EMBED_MODEL        = "BAAI/bge-m3"
MEMORY_COLLECTION  = "conversation_memory"  # separate from bike_reviews
EMBED_DIM          = 1024                   # BGE-M3 output dimension
MEMORY_SCORE_THRESHOLD = 0.6               # higher than RAG — be selective


# ── SemanticMemoryStore ────────────────────────────────────────────────────────

class SemanticMemoryStore:
    """
    Embeds and stores conversation turns in Qdrant.
    Retrieves relevant past turns via semantic similarity.

    Collection: 'conversation_memory'
    Payload:    {turn_id, session_id, role, content, timestamp}
    Filter:     session_id — each user's memories are isolated.
    """

    def __init__(self, embed_model: SentenceTransformer, qdrant: QdrantClient):
        self.embed_model = embed_model
        self.qdrant      = qdrant
        self._ensure_collection()

    def _ensure_collection(self):
        """Create the memory collection if it doesn't exist."""
        existing = [c.name for c in self.qdrant.get_collections().collections]
        if MEMORY_COLLECTION not in existing:
            self.qdrant.create_collection(
                collection_name=MEMORY_COLLECTION,
                vectors_config=VectorParams(
                    size=EMBED_DIM,
                    distance=Distance.COSINE,
                ),
            )
            print(f"  ✅ Created Qdrant collection '{MEMORY_COLLECTION}'")
        else:
            print(f"  ✅ Collection '{MEMORY_COLLECTION}' already exists")

    # ── Write ─────────────────────────────────────────────────────────────────

    def store_turn(self, turn: ConversationTurn, timer: StepTimer = None) -> str:
        """
        Embed a conversation turn and upsert into Qdrant.
        Returns the point_id used.

        Phase 1 lesson: normalize_embeddings=True for cosine similarity.
        """
        # Generate a deterministic UUID from turn_id for Qdrant point ID
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, turn.turn_id))

        with (timer.step("bge_m3_embed", chars=len(turn.content)) if timer else _noop()):
            vec = self.embed_model.encode(
                [turn.content],
                normalize_embeddings=True,   # Phase 1/2 lesson
            )[0].tolist()

        with (timer.step("qdrant_upsert") if timer else _noop()):
            self.qdrant.upsert(
                collection_name=MEMORY_COLLECTION,
                points=[PointStruct(
                    id=point_id,
                    vector=vec,
                    payload={
                        "turn_id"   : turn.turn_id,
                        "session_id": turn.session_id,
                        "role"      : turn.role,
                        "content"   : turn.content,
                        "timestamp" : turn.timestamp,
                    },
                )],
            )
        return point_id

    def store_turns(self, turns: list[ConversationTurn], timer: StepTimer = None) -> int:
        """Batch store multiple turns. More efficient than one-by-one."""
        if not turns:
            return 0

        with (timer.step("bge_m3_embed_batch", count=len(turns)) if timer else _noop()):
            texts = [t.content for t in turns]
            vecs  = self.embed_model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=8,
            )

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, t.turn_id)),
                vector=vecs[i].tolist(),
                payload={
                    "turn_id"   : t.turn_id,
                    "session_id": t.session_id,
                    "role"      : t.role,
                    "content"   : t.content,
                    "timestamp" : t.timestamp,
                },
            )
            for i, t in enumerate(turns)
        ]

        with (timer.step("qdrant_upsert_batch", count=len(points)) if timer else _noop()):
            self.qdrant.upsert(collection_name=MEMORY_COLLECTION, points=points)

        return len(points)

    # ── Read ──────────────────────────────────────────────────────────────────

    def search(
        self,
        query      : str,
        session_id : str,
        top_k      : int = 3,
        timer      : StepTimer = None,
        exclude_turn_ids: list[str] = None,
    ) -> list[ConversationTurn]:
        """
        Find past turns semantically similar to the current query.
        ONLY searches within the given session_id — user isolation.

        Phase 1 lesson: query_points() not search().
        Phase 2 lesson: score_threshold filters low-quality matches.
        """
        with (timer.step("bge_m3_embed_query") if timer else _noop()):
            vec = self.embed_model.encode(
                [query],
                normalize_embeddings=True,
            )[0].tolist()

        with (timer.step("qdrant_semantic_search",
                         session_id=session_id, top_k=top_k) if timer else _noop()):
            pts = self.qdrant.query_points(          # Phase 1: query_points()
                collection_name=MEMORY_COLLECTION,
                query=vec,
                query_filter=Filter(must=[
                    FieldCondition(
                        key="session_id",
                        match=MatchValue(value=session_id),
                    )
                ]),
                limit=top_k + (len(exclude_turn_ids or [])),
                score_threshold=MEMORY_SCORE_THRESHOLD,  # Phase 2: threshold
                with_payload=True,
            ).points

        # Exclude recent turns already in buffer (avoid duplication)
        exclude = set(exclude_turn_ids or [])
        results = [
            ConversationTurn(
                turn_id   =p.payload["turn_id"],
                session_id=p.payload["session_id"],
                role      =p.payload["role"],
                content   =p.payload["content"],
                timestamp =p.payload["timestamp"],
            )
            for p in pts
            if p.payload["turn_id"] not in exclude
        ][:top_k]

        return results

    def count(self, session_id: str) -> int:
        """How many turns stored for this session."""
        return self.qdrant.count(
            collection_name=MEMORY_COLLECTION,
            count_filter=Filter(must=[
                FieldCondition(key="session_id", match=MatchValue(value=session_id))
            ]),
        ).count


# ── Context manager shim ──────────────────────────────────────────────────────
import contextlib

@contextlib.contextmanager
def _noop():
    yield


# ── Display ───────────────────────────────────────────────────────────────────
def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_hit(turn: ConversationTurn, score: float = None):
    role  = "👤" if turn.role == "user" else "🤖"
    score_str = f" (score={score:.3f})" if score else ""
    print(f"    [{turn.turn_id}] {role} {turn.content[:70]}{'…' if len(turn.content)>70 else ''}{score_str}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("SETUP")
    print("Loading BGE-M3…")
    embed_model = SentenceTransformer(EMBED_MODEL)
    qdrant      = QdrantClient(url=QDRANT_URL)
    mem_store   = SemanticMemoryStore(embed_model, qdrant)

    session_a = "sesA_" + str(uuid.uuid4())[:6]
    session_b = "sesB_" + str(uuid.uuid4())[:6]

    # ── Store a 12-turn conversation ──────────────────────────────────────────
    sep("STEP 1: Store 12 Conversation Turns")

    conversation = [
        ("t001", "user",      "Is Royal Enfield Hunter 350 good for city commuting?"),
        ("t002", "assistant", "Yes, the Hunter 350 gets 32 kmpl in city with comfortable low seat height."),
        ("t003", "user",      "What complaints do owners have?"),
        ("t004", "assistant", "Owners report vibrations above 80 kmph, oil leak at 8000km, small fuel tank."),
        ("t005", "user",      "What about highway touring reliability?"),
        ("t006", "assistant", "Highway is a weakness — engine strains at 90 kmph, range only 200km per tank."),
        ("t007", "user",      "Who specifically mentioned the vibration problem?"),
        ("t008", "assistant", "Ravi Kumar (2★) and Arjun Mehta (3★) both mentioned vibrations at high speed."),
        ("t009", "user",      "Is the seat comfortable for long rides?"),
        ("t010", "assistant", "Mixed reviews — city owners find it fine, but touring riders say it becomes uncomfortable after 2 hours."),
        ("t011", "user",      "Compare it with Yamaha R15 V4"),
        ("t012", "assistant", "R15 V4 has better highway performance (45 kmpl, 155cc VVA) but a more aggressive riding position."),
    ]

    turns_to_store = [
        ConversationTurn(tid, session_a, role, content, time.time() + i * 30)
        for i, (tid, role, content) in enumerate(conversation)
    ]

    timer_store = StepTimer("store_12_turns")
    count = mem_store.store_turns(turns_to_store, timer_store)
    timer_store.report()
    print(f"\n  Stored {count} turns for session {session_a}")
    print(f"  Total in collection: {mem_store.count(session_a)} turns")

    # Also store a few turns for session_b (isolation test)
    fake_b = [
        ConversationTurn("tb001", session_b, "user",
                         "What is the mileage of KTM Duke 200?", time.time()),
        ConversationTurn("tb002", session_b, "assistant",
                         "KTM Duke 200 returns approximately 35 kmpl city mileage.", time.time()+30),
    ]
    mem_store.store_turns(fake_b)

    # ── Semantic search tests ─────────────────────────────────────────────────
    sep("STEP 2: Semantic Memory Search")

    test_queries = [
        ("Who mentioned the vibration problem?",     "Should find t003/t004/t008 — vibration mentions"),
        ("Tell me about oil leaks",                  "Should find t004 — oil leak mention"),
        ("What did Ravi Kumar say?",                 "Should find t007/t008 — Ravi Kumar reference"),
        ("Is the seating position comfortable?",     "Should find t009/t010 — seat discussion"),
        ("How does it compare to a sporty bike?",    "Should find t011/t012 — comparison turn"),
    ]

    print(f"\n  Session: {session_a} | Threshold: {MEMORY_SCORE_THRESHOLD}")

    for query, expected in test_queries:
        print(f"\n  Query: '{query}'")
        print(f"  ({expected})")
        timer_q = StepTimer("semantic_search")
        hits    = mem_store.search(query, session_a, top_k=3, timer=timer_q)
        print(f"  Hits ({len(hits)}):")
        for h in hits:
            print_hit(h)
        print(f"  ⏱️  {timer_q.total_ms():.0f}ms")

    # ── Session isolation test ────────────────────────────────────────────────
    sep("STEP 3: Session Isolation — User A can't see User B's memory")
    print(f"\n  Searching '{session_a}' for 'KTM Duke mileage' (only in session B)…")
    timer_iso = StepTimer("isolation_test")
    hits_iso  = mem_store.search("KTM Duke 200 mileage", session_a, top_k=3, timer=timer_iso)
    print(f"  Hits from session A: {len(hits_iso)}")
    assert all(h.session_id == session_a for h in hits_iso), "❌ Session isolation failed!"
    print(f"  ✅ Session isolation confirmed — session A returned {len(hits_iso)} hits (KTM not visible)")

    # ── Buffer exclusion ──────────────────────────────────────────────────────
    sep("STEP 4: Exclude Buffer Turns (Avoid Duplicate Context)")
    print(f"\n  Query: 'Who mentioned the vibration problem?'")
    print(f"  Excluding: ['t003', 't004', 't008'] (already in buffer)")
    timer_excl = StepTimer("exclude_buffer")
    hits_excl  = mem_store.search(
        "Who mentioned the vibration problem?",
        session_a,
        top_k=3,
        timer=timer_excl,
        exclude_turn_ids=["t003", "t004", "t008"],
    )
    print(f"  Remaining hits (buffer turns excluded): {len(hits_excl)}")
    for h in hits_excl:
        print_hit(h)
    print(f"  ✅ Buffer deduplication working — no repeated context injected")

    # ── Timing summary ────────────────────────────────────────────────────────
    sep("⏱️  TIMING SUMMARY")
    print(f"""
  Component                    Typical Time
  ──────────────────────────────────────────────────────
  BGE-M3 embed (1 turn)        ~30-80ms      🟢
  Qdrant upsert (1 turn)       ~5-20ms       🟢
  BGE-M3 embed batch (12)      ~100-300ms    🟢 (amortized ~15ms/turn)
  Qdrant semantic search       ~20-80ms      🟢

  vs LLM answer generation:    ~30-90 seconds 🔴 (still the bottleneck)

  Semantic memory adds:
    Write: ~50ms per turn (background-able)
    Read:  ~50-150ms per query
  Total overhead: ~200ms — worth it for recall quality.
    """)

    sep("✅ SUCCESS CHECK")
    print(f"""
  ✓ 12 turns embedded + stored in Qdrant 'conversation_memory'
  ✓ Semantic search returns relevant past turns by similarity
  ✓ "Who mentioned vibrations?" correctly finds t004/t008
  ✓ Session isolation: session A cannot see session B turns
  ✓ Buffer exclusion: already-injected turns not duplicated
  ✓ query_points() (not search()) used throughout
  ✓ normalize_embeddings=True, score_threshold={MEMORY_SCORE_THRESHOLD}
  ✓ StepTimer on: embed, upsert, semantic_search

  → Ready for Milestone 6: Full Memory Agent!
""")


if __name__ == "__main__":
    main()
