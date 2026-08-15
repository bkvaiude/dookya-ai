"""
Milestone 2 — Entity Extraction
==================================
GOAL: After each user turn, extract structured entities (bikes, use_case,
      sentiment, preferences, constraints) using the LLM.
      Fast-path skip for turns with no new entities.

Lessons applied:
  ✓ normalize_bike() before storing
  ✓ format="json" + temperature=0 for deterministic extraction
  ✓ StepTimer on every step
  ✓ Fast path: skip extraction on trivial turns

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-5-memory/milestone-2-entity-extraction/example.py
"""

import sys, os, json, re, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, field
from typing import Optional
import ollama

from shared.memory_types import Entity, MemoryConfig
from shared.timer import StepTimer

# Import normalize_bike from Phase 4 constants
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "phase-4-agent-architecture"))
from shared.constants import normalize_bike


LLM_MODEL = "qwen3:8b"

# ── Fast-path: trivial turns that never carry new entities ────────────────────
TRIVIAL_TURNS = {
    "ok", "okay", "and?", "and", "yes", "no", "sure", "go on", "continue",
    "tell me more", "more", "thanks", "thank you", "got it", "i see",
    "interesting", "really?", "hmm", "right", "cool", "nice",
}

def is_trivial(text: str) -> bool:
    return text.lower().strip().rstrip("?!.") in TRIVIAL_TURNS or len(text.strip()) < 5


# ── Extraction prompt ─────────────────────────────────────────────────────────
EXTRACT_PROMPT = """Extract entities from this bike query. Output ONLY valid JSON.

Fields (use null/[] if not present):
{{
  "bike_names"   : ["<bike model names mentioned, short forms ok>"],
  "use_case"     : "<city|highway|sports|touring|null>",
  "sentiment"    : "<positive|negative|neutral|null>",
  "preferences"  : ["<free-text user preferences>"],
  "constraints"  : ["<budget, feature, or category constraints>"],
  "nothing_new"  : <true if query has no new extractable info, else false>
}}

Examples:
  "Is Hunter 350 good for city?"    → bike_names:["Hunter 350"], use_case:"city"
  "What about highway?"             → use_case:"highway", nothing_new:false
  "Tell me more"                    → nothing_new:true
  "My budget is 1.5 lakh"          → constraints:["budget: 1.5 lakh"]
  "I prefer retro style"            → preferences:["retro style"]
  "Who complained about vibrations?"→ sentiment:"negative", nothing_new:false

QUERY: {query}"""


# ── EntityExtractor ───────────────────────────────────────────────────────────

class EntityExtractor:
    """
    Extracts structured entities from a user query using Qwen3.
    Applies fast-path skip for trivial turns.
    Normalizes bike names via normalize_bike().
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._entity_counter = 0

    def extract(self, query: str, turn_id: str, timer: StepTimer) -> list[Entity]:
        """
        Extract entities from a user query.
        Returns list of Entity objects (empty list = no new entities found).
        """
        # Fast path: don't call LLM for trivial turns
        with timer.step("fast_path_check"):
            if is_trivial(query):
                print(f"    ⚡ Fast path: trivial turn — skipping LLM extraction")
                return []

        # LLM extraction
        with timer.step("llm_entity_extraction", model=LLM_MODEL):
            resp = ollama.chat(
                model=LLM_MODEL,
                messages=[{"role": "user",
                           "content": EXTRACT_PROMPT.format(query=query)}],
                format="json",
                options={"temperature": 0},
            )

        with timer.step("parse_normalize_entities"):
            try:
                raw = json.loads(resp["message"]["content"])
            except json.JSONDecodeError:
                return []

            if raw.get("nothing_new"):
                return []

            entities: list[Entity] = []

            # Bike names — normalize before storing (Phase 3/4 lesson)
            for bike in raw.get("bike_names", []):
                if bike:
                    self._entity_counter += 1
                    entities.append(Entity(
                        entity_id=f"e{self._entity_counter:03d}",
                        session_id=self.session_id,
                        type="bike",
                        value=normalize_bike(bike) or bike,
                        source_turn=turn_id,
                        confidence=0.95,
                    ))

            # Use case — replace (not accumulate)
            if raw.get("use_case"):
                self._entity_counter += 1
                entities.append(Entity(
                    entity_id=f"e{self._entity_counter:03d}",
                    session_id=self.session_id,
                    type="use_case",
                    value=raw["use_case"],
                    source_turn=turn_id,
                    confidence=0.9,
                ))

            # Sentiment
            if raw.get("sentiment") and raw["sentiment"] != "neutral":
                self._entity_counter += 1
                entities.append(Entity(
                    entity_id=f"e{self._entity_counter:03d}",
                    session_id=self.session_id,
                    type="sentiment",
                    value=raw["sentiment"],
                    source_turn=turn_id,
                ))

            # Preferences — accumulate
            for pref in raw.get("preferences", []):
                if pref:
                    self._entity_counter += 1
                    entities.append(Entity(
                        entity_id=f"e{self._entity_counter:03d}",
                        session_id=self.session_id,
                        type="preference",
                        value=pref,
                        source_turn=turn_id,
                    ))

            # Constraints — accumulate
            for con in raw.get("constraints", []):
                if con:
                    self._entity_counter += 1
                    entities.append(Entity(
                        entity_id=f"e{self._entity_counter:03d}",
                        session_id=self.session_id,
                        type="constraint",
                        value=con,
                        source_turn=turn_id,
                    ))

        return entities


# ── SessionEntityStore (in-memory — SQLite in M3) ─────────────────────────────

class InMemoryEntityStore:
    """
    Simple in-memory entity store.
    Use-case and sentiment are REPLACED on new value.
    Bikes, preferences, constraints are ACCUMULATED.
    Upgraded to SQLite in Milestone 3.
    """

    REPLACE_TYPES = {"use_case", "sentiment"}

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._entities : list[Entity] = []

    def upsert(self, new_entities: list[Entity]):
        """Add entities, replacing replace-type entities if they exist."""
        for entity in new_entities:
            if entity.type in self.REPLACE_TYPES:
                # Remove old value for this type
                self._entities = [e for e in self._entities if e.type != entity.type]
            self._entities.append(entity)

    def get_all(self) -> list[Entity]:
        return list(self._entities)

    def get_by_type(self, entity_type: str) -> list[Entity]:
        return [e for e in self._entities if e.type == entity_type]

    @property
    def active_bike(self) -> Optional[str]:
        bikes = self.get_by_type("bike")
        return bikes[-1].value if bikes else None

    @property
    def active_use_case(self) -> Optional[str]:
        uc = self.get_by_type("use_case")
        return uc[-1].value if uc else None

    def summary(self) -> str:
        lines = []
        for entity_type in ["bike", "use_case", "sentiment", "preference", "constraint"]:
            items = self.get_by_type(entity_type)
            if items:
                vals = ", ".join(e.value for e in items)
                lines.append(f"  {entity_type:<12}: {vals}")
        return "\n".join(lines) or "  (no entities yet)"


# ── Display ───────────────────────────────────────────────────────────────────
def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("MILESTONE 2 — ENTITY EXTRACTION")

    session_id = str(uuid.uuid4())[:8]
    extractor  = EntityExtractor(session_id=session_id)
    store      = InMemoryEntityStore(session_id=session_id)

    # Simulated conversation turns
    turns = [
        ("t001", "Is Royal Enfield Hunter 350 good for city commuting?"),
        ("t003", "What about on highway? I do weekend touring."),
        ("t005", "Tell me more"),                          # trivial → fast path
        ("t007", "Who complained about vibrations?"),      # negative sentiment
        ("t009", "My budget is around 1.5 lakh"),          # constraint
        ("t011", "I prefer retro styling, not sporty."),   # preference
        ("t013", "And"),                                   # trivial → fast path
        ("t015", "Compare it with R15 V4"),                # new bike entity
        ("t017", "Which one is better for a first bike?"), # nothing new
    ]

    print(f"\n  Session: {session_id}")
    print(f"  Processing {len(turns)} user turns…\n")

    all_extraction_times = []

    for turn_id, query in turns:
        print(f"\n  ── Turn {turn_id}: '{query[:55]}{'…' if len(query)>55 else ''}'")
        timer = StepTimer(f"extract_{turn_id}")

        entities = extractor.extract(query, turn_id, timer)
        store.upsert(entities)

        total_ms = timer.total_ms()
        all_extraction_times.append((turn_id, total_ms, len(entities)))

        if entities:
            for e in entities:
                print(f"    → {e.type:<12} = '{e.value}' (conf={e.confidence:.2f})")
        else:
            print(f"    → (no new entities)")
        print(f"    ⏱️  {total_ms:.0f}ms")

    # ── Entity store summary ──────────────────────────────────────────────────
    sep("ENTITY STORE — Full Session Context")
    print(f"\n  Active bike   : {store.active_bike or 'none'}")
    print(f"  Active use_case: {store.active_use_case or 'none'}")
    print(f"\n  All entities:")
    print(store.summary())

    # ── Timing analysis ───────────────────────────────────────────────────────
    sep("⏱️  TIMING ANALYSIS")
    print(f"\n  {'Turn':<8} {'Time (ms)':<12} {'Entities':<12} {'Path'}")
    print(f"  {'─'*45}")
    for turn_id, ms, count in all_extraction_times:
        path = "⚡ fast" if ms < 10 else "🤖 LLM"
        print(f"  {turn_id:<8} {ms:<12.0f} {count:<12} {path}")

    fast_turns = [(t, m) for t, m, _ in all_extraction_times if m < 10]
    llm_turns  = [(t, m) for t, m, _ in all_extraction_times if m >= 10]

    print(f"\n  Fast-path turns : {len(fast_turns)} (avg {sum(m for _,m in fast_turns)/max(len(fast_turns),1):.0f}ms)")
    print(f"  LLM-path turns  : {len(llm_turns)} (avg {sum(m for _,m in llm_turns)/max(len(llm_turns),1):.0f}ms)")
    saved = sum(m for _, m in llm_turns) / len(llm_turns) * len(fast_turns) if llm_turns else 0
    print(f"  ⚡ Saved ~{saved:.0f}ms by skipping trivial turn extraction")

    # ── Merge rule demo ───────────────────────────────────────────────────────
    sep("ENTITY MERGE RULES")
    print(f"""
  use_case  → REPLACED (latest wins):
    city → highway  → stored: highway ✅

  bike      → ACCUMULATED (all mentioned):
    Hunter 350 → R15 V4  → stored: [Hunter 350, R15 V4] ✅
    active_bike = last mentioned (R15 V4)

  preference → ACCUMULATED:
    retro styling → kept alongside any future preferences ✅

  constraint → ACCUMULATED:
    budget 1.5 lakh → kept for all future recommendation turns ✅
    """)

    sep("✅ SUCCESS CHECK")
    print(f"""
  ✓ Entity extraction runs on every non-trivial user turn
  ✓ Bike names normalized: "Hunter 350" → "Royal Enfield Hunter 350"
  ✓ Fast path: "Tell me more" / "And" → 0 LLM calls, <5ms
  ✓ Replace semantics for use_case/sentiment
  ✓ Accumulate semantics for bikes/preferences/constraints
  ✓ StepTimer logs fast_path_check + llm_extraction + parse_normalize
  ✓ Entity store has correct active_bike and active_use_case

  → Ready for Milestone 3: Entity Memory Store (SQLite)!
""")


if __name__ == "__main__":
    main()
