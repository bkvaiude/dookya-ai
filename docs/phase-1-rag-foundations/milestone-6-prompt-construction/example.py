"""
Milestone 6 — Prompt Construction
====================================
GOAL: Learn how to build effective RAG prompts that ground LLM responses
      in retrieved evidence and prevent hallucination.

Prerequisites:
    ✅ None — pure Python, no services needed for this milestone.
    (We construct prompts without calling the LLM yet — that's Milestone 7.)

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-6-prompt-construction/example.py
"""

from dataclasses import dataclass
from typing import List


# ---------------------------------------------------------------------------
# Simulated retrieved chunks (as if returned from Qdrant — Milestone 5)
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    text: str
    bike_name: str
    reviewer: str
    rating: int
    use_case: str
    score: float  # Similarity score from Qdrant


# These are the chunks Qdrant would return for "What do owners complain about Hunter 350?"
RETRIEVED_CHUNKS = [
    RetrievedChunk(
        text="Significant vibrations above 80 kmph on the highway. The single-channel ABS sometimes feels inadequate during emergency braking.",
        bike_name="Royal Enfield Hunter 350",
        reviewer="Arjun Mehta",
        rating=3,
        use_case="city",
        score=0.87,
    ),
    RetrievedChunk(
        text="At 90-100 kmph the engine struggles and vibrations get intense. Fuel tank is small — you need to stop every 200km.",
        bike_name="Royal Enfield Hunter 350",
        reviewer="Ravi Kumar",
        rating=2,
        use_case="highway",
        score=0.83,
    ),
    RetrievedChunk(
        text="The seat becomes uncomfortable after 2 hours of riding — needs a better cushion.",
        bike_name="Royal Enfield Hunter 350",
        reviewer="Arjun Mehta",
        rating=3,
        use_case="city",
        score=0.79,
    ),
    RetrievedChunk(
        text="Had one warranty issue — engine oil leak at 8000km. Dealer resolved it but took 10 days.",
        bike_name="Royal Enfield Hunter 350",
        reviewer="Ravi Kumar",
        rating=2,
        use_case="highway",
        score=0.74,
    ),
]

USER_QUESTION = "What do owners complain about Hunter 350?"


# ---------------------------------------------------------------------------
# Context Formatters — different ways to format retrieved chunks
# ---------------------------------------------------------------------------

def format_context_simple(chunks: List[RetrievedChunk]) -> str:
    """
    Simplest format: just concatenate the review texts.
    Fast but loses reviewer/rating metadata.
    """
    return "\n\n".join([chunk.text for chunk in chunks])


def format_context_with_metadata(chunks: List[RetrievedChunk]) -> str:
    """
    Rich format: include reviewer name, rating, and use case.
    More informative — lets LLM reference sources.
    """
    sections = []
    for i, chunk in enumerate(chunks, 1):
        stars = "⭐" * chunk.rating
        section = (
            f"[Review {i} — {chunk.reviewer}, Rating: {stars}, Use Case: {chunk.use_case}]\n"
            f"{chunk.text}"
        )
        sections.append(section)
    return "\n\n".join(sections)


def format_context_with_scores(chunks: List[RetrievedChunk]) -> str:
    """
    Debug format: include similarity scores (useful during development).
    Not shown to users in production.
    """
    sections = []
    for chunk in chunks:
        section = (
            f"[{chunk.reviewer} | Score: {chunk.score:.3f} | {'⭐'*chunk.rating}]\n"
            f"{chunk.text}"
        )
        sections.append(section)
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Prompt Templates — different prompting strategies
# ---------------------------------------------------------------------------

def build_prompt_v1_basic(context: str, question: str) -> str:
    """
    Version 1: Basic RAG prompt.
    Simple and straightforward.
    """
    return f"""You are a helpful assistant.

Context:
{context}

Question: {question}
Answer:"""


def build_prompt_v2_constrained(context: str, question: str) -> str:
    """
    Version 2: Constrained RAG prompt.
    Explicitly tells LLM to answer ONLY from context.
    This is the key anti-hallucination instruction.
    """
    return f"""You are a bike product expert. 
Answer the user's question ONLY using the owner reviews provided below.
If the answer is not found in the reviews, respond with: "I don't have enough review data to answer that."
Do not use your general knowledge — stick to the reviews.

OWNER REVIEWS:
{context}

USER QUESTION: {question}

ANSWER (based only on the reviews above):"""


def build_prompt_v3_structured(context: str, question: str) -> str:
    """
    Version 3: Structured output prompt.
    Asks for a specific format — bullet points.
    Easier for users to scan.
    """
    return f"""You are a bike product analyst helping users make informed purchase decisions.

You have been provided with real owner reviews below.
Your task: Summarize the complaints mentioned in the reviews as a structured list.

Rules:
1. Only include issues mentioned by at least one reviewer.
2. Cite the reviewer's name for each issue.
3. Do not add information from outside the reviews.
4. Format as bullet points.

OWNER REVIEWS:
{context}

QUESTION: {question}

RESPONSE (in bullet points):"""


def build_prompt_v4_production(context: str, question: str, bike_name: str) -> str:
    """
    Version 4: Production-ready prompt.
    This is closest to what we'll use in the final app.
    
    Key features:
    - Clear role and expertise
    - Explicit grounding instruction  
    - Graceful failure ("I don't know")
    - Structured format request
    - Includes bike name for context
    """
    return f"""You are Dookya AI, an expert bike advisor that helps users make informed purchase decisions based on real owner experiences.

You are analyzing reviews for the {bike_name}.

OWNER REVIEWS (retrieved from your knowledge base):
---
{context}
---

USER QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY using information from the owner reviews above
- If a complaint is mentioned by multiple reviewers, emphasize it
- Structure your response clearly with bullet points for complaints
- Cite reviewer names to add credibility (e.g., "According to Arjun Mehta...")
- If the reviews don't address the question, say: "The available reviews don't cover this specific topic"
- Keep your response concise and actionable

YOUR RESPONSE:"""


# ---------------------------------------------------------------------------
# Token Counter (approximation)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Rough token count estimate: ~1 token per 4 characters."""
    return len(text) // 4


# ---------------------------------------------------------------------------
# Main: Compare all prompt strategies
# ---------------------------------------------------------------------------

def print_separator(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_prompt(label: str, prompt: str):
    token_count = estimate_tokens(prompt)
    print(f"\n  ── {label} ──")
    print(f"  Estimated tokens: ~{token_count}")
    print(f"  {'─'*60}")
    # Print with indentation
    for line in prompt.split("\n"):
        print(f"  {line}")
    print(f"  {'─'*60}")


def main():
    # --- Show what we're working with ---
    print_separator("INPUT: RETRIEVED CHUNKS FROM QDRANT")
    print(f"\n  User Question: '{USER_QUESTION}'")
    print(f"\n  Retrieved {len(RETRIEVED_CHUNKS)} chunks:\n")
    for i, chunk in enumerate(RETRIEVED_CHUNKS):
        print(f"  [{i+1}] Score={chunk.score:.3f} | {chunk.reviewer}")
        print(f"       {chunk.text[:70]}...")
        print()

    # --- Build different context formats ---
    print_separator("CONTEXT FORMATS")

    context_simple = format_context_simple(RETRIEVED_CHUNKS)
    context_rich = format_context_with_metadata(RETRIEVED_CHUNKS)
    context_debug = format_context_with_scores(RETRIEVED_CHUNKS)

    print(f"\n  FORMAT 1 — Simple (just text):")
    print(f"  {'─'*40}")
    print(f"  {context_simple[:200]}...")

    print(f"\n  FORMAT 2 — Rich (with metadata) ← WE USE THIS:")
    print(f"  {'─'*40}")
    print(f"  {context_rich[:300]}...")

    # --- Build and compare prompts ---
    print_separator("PROMPT VERSIONS COMPARISON")

    context = context_rich  # Use the rich format

    prompts = [
        ("V1 Basic", build_prompt_v1_basic(context, USER_QUESTION)),
        ("V2 Constrained (anti-hallucination)", build_prompt_v2_constrained(context, USER_QUESTION)),
        ("V3 Structured output", build_prompt_v3_structured(context, USER_QUESTION)),
        ("V4 Production (final)", build_prompt_v4_production(context, USER_QUESTION, "Royal Enfield Hunter 350")),
    ]

    print("\n  Token counts comparison:")
    for label, prompt in prompts:
        tokens = estimate_tokens(prompt)
        bar = "█" * (tokens // 30)
        print(f"  {label:<40} ~{tokens:>4} tokens  {bar}")

    # --- Show the production prompt in full ---
    print_separator("PRODUCTION PROMPT (Full View — Milestone 7 will send this to Qwen3)")
    production_prompt = build_prompt_v4_production(
        context_rich, USER_QUESTION, "Royal Enfield Hunter 350"
    )
    print()
    for line in production_prompt.split("\n"):
        print(f"  {line}")

    # --- Hallucination risk explanation ---
    print_separator("WHY GROUNDING MATTERS: Hallucination Risk")
    print("""
  WITHOUT RAG context:
    Q: "What do owners complain about Hunter 350?"
    A: "Owners complain about engine issues, fuel economy, and... [made up details]"
       ↑ The LLM invents plausible-sounding but unverified claims.

  WITH RAG context (grounded):
    Q: "What do owners complain about Hunter 350?"  
    A: "According to Arjun Mehta, significant vibrations occur above 80 kmph.
        Ravi Kumar also noted the engine struggles at 90-100 kmph..."
       ↑ Every claim is traceable to a real review. Zero hallucination risk.
    """)

    # --- Key prompt engineering rules summary ---
    print_separator("📋 PROMPT ENGINEERING RULES TO REMEMBER")
    rules = [
        "1. Always include 'Answer ONLY from the context' — prevents hallucination",
        "2. Always add 'Say I don't know if not in context' — graceful failure",
        "3. Include reviewer metadata (name, rating) — builds user trust",
        "4. Keep context to 3-7 chunks — quality over quantity",
        "5. Use structured output requests (bullet points) — better UX",
        "6. Give the LLM a clear role (Dookya AI bike advisor)",
    ]
    for rule in rules:
        print(f"  {rule}")

    # --- Success ---
    print_separator("✅ SUCCESS CHECK")
    print(f"  ✓ Built 4 prompt versions with different strategies")
    print(f"  ✓ Production prompt is grounded, structured, and anti-hallucination")
    print(f"  ✓ Estimated token count: ~{estimate_tokens(production_prompt)} (well within Qwen3 limit)")
    print(f"  ✓ Context includes reviewer metadata for credibility")
    print(f"\n  → Ready for Milestone 7: Full RAG Pipeline!")


if __name__ == "__main__":
    main()
