"""
shared/memory_types.py
========================
Core data types for Phase 5 Memory.
Used by all milestones — single source of truth.

Designed to extend Phase 4's AgentState naturally.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Optional, Any


# ── Configuration ──────────────────────────────────────────────────────────────
@dataclass
class MemoryConfig:
    """Tunable knobs — change once, applies everywhere in Phase 5."""
    buffer_max_turns       : int   = 10     # last N turns kept in buffer
    entity_max_per_session : int   = 20     # max entities tracked per session
    semantic_top_k         : int   = 3      # how many past turns to retrieve semantically
    semantic_score_threshold: float = 0.6   # min similarity to inject past turn
    db_path                : str   = ":memory:"  # SQLite path; use file path for persistence


# ── Conversation Turn ──────────────────────────────────────────────────────────
@dataclass
class ConversationTurn:
    """
    A single exchange in a conversation.
    Stored in the buffer and as embeddings in Qdrant (semantic memory).
    """
    turn_id    : str            = field(default_factory=lambda: str(uuid.uuid4())[:8])
    session_id : str            = ""
    role       : str            = "user"       # "user" | "assistant"
    content    : str            = ""
    timestamp  : float          = field(default_factory=time.time)
    intent_type: Optional[str]  = None         # from Phase 4 IntentType
    entities   : dict           = field(default_factory=dict)  # bikes, use_case, etc.
    tool_used  : Optional[str]  = None         # which tool was called
    duration_ms: float          = 0.0          # how long this turn took

    def to_text(self) -> str:
        """Human-readable summary for prompt injection."""
        role_label = "User" if self.role == "user" else "Assistant"
        return f"{role_label}: {self.content}"

    def to_dict(self) -> dict:
        return {
            "turn_id"    : self.turn_id,
            "session_id" : self.session_id,
            "role"       : self.role,
            "content"    : self.content,
            "timestamp"  : self.timestamp,
            "intent_type": self.intent_type,
            "entities"   : self.entities,
            "tool_used"  : self.tool_used,
            "duration_ms": self.duration_ms,
        }


# ── Entity ─────────────────────────────────────────────────────────────────────
@dataclass
class Entity:
    """
    A fact extracted from a conversation turn.
    e.g. {type: "bike", value: "Royal Enfield Hunter 350", source_turn: "t3"}

    Entity types we track:
      bike        — a bike model mentioned
      use_case    — city / highway / sports
      sentiment   — positive / negative (user's attitude)
      preference  — user expressed a preference
      constraint  — budget / category / feature constraint
    """
    entity_id  : str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    session_id : str   = ""
    type       : str   = ""        # bike | use_case | sentiment | preference | constraint
    value      : str   = ""        # the actual entity value
    source_turn: str   = ""        # turn_id where this was extracted
    confidence : float = 1.0
    timestamp  : float = field(default_factory=time.time)

    def to_text(self) -> str:
        return f"{self.type}: {self.value}"


# ── Memory Snapshot ────────────────────────────────────────────────────────────
@dataclass
class MemorySnapshot:
    """
    Everything the agent knows about the current conversation.
    Passed to MemoryAugmentedPrompt builder (M4).
    """
    session_id       : str                  = ""
    buffer           : list[ConversationTurn] = field(default_factory=list)
    entities         : list[Entity]           = field(default_factory=list)
    semantic_matches : list[ConversationTurn] = field(default_factory=list)  # from M5

    @property
    def current_bike(self) -> Optional[str]:
        """Most recently mentioned bike — used to resolve 'it', 'the bike' references."""
        bike_entities = [e for e in self.entities if e.type == "bike"]
        return bike_entities[-1].value if bike_entities else None

    @property
    def current_use_case(self) -> Optional[str]:
        uc_entities = [e for e in self.entities if e.type == "use_case"]
        return uc_entities[-1].value if uc_entities else None

    def summary_text(self, max_turns: int = 5) -> str:
        """Compact text summary of conversation so far — injected into prompts."""
        lines = []

        # Recent buffer turns
        recent = self.buffer[-max_turns:] if self.buffer else []
        if recent:
            lines.append("RECENT CONVERSATION:")
            lines.extend(f"  {t.to_text()}" for t in recent)

        # Active entities
        if self.entities:
            lines.append("\nCURRENT CONTEXT:")
            if self.current_bike:
                lines.append(f"  Active bike  : {self.current_bike}")
            if self.current_use_case:
                lines.append(f"  Active use_case: {self.current_use_case}")
            prefs = [e for e in self.entities if e.type == "preference"]
            if prefs:
                lines.append(f"  User preferences: {', '.join(e.value for e in prefs[-3:])}")

        # Semantic memory hits
        if self.semantic_matches:
            lines.append("\nRELATED PAST DISCUSSIONS:")
            for t in self.semantic_matches:
                lines.append(f"  [{t.turn_id}] {t.to_text()[:80]}")

        return "\n".join(lines)
