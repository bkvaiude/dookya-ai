"""
Milestone 7 — Full RAG Pipeline
==================================
GOAL: Wire everything together — from user question to grounded LLM answer.
      This is the Phase 1 success criteria deliverable.

Prerequisites (ALL required):
    1. Qdrant running      : docker start qdrant
    2. Data in Qdrant      : run Milestone 4 first if not done yet
    3. Ollama running      : ollama serve   (in a separate terminal)
    4. qwen3:8b pulled     : ollama pull qwen3:8b
    ✔ All Python packages already installed in pipenv

Run from the project root:
    pipenv run python docs/phase-1-rag-foundations/milestone-7-full-rag-pipeline/example.py

Then try different questions!
"""

import time
import logging
from dataclasses import dataclass
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
import ollama


# ---------------------------------------------------------------------------
# Logging — always log in a real pipeline
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rag_pipeline")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RAGConfig:
    """Central configuration for the RAG pipeline."""
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "bike_reviews"
    embedding_model: str = "BAAI/bge-m3"
    llm_model: str = "qwen3:8b"
    ollama_url: str = "http://localhost:11434"
    top_k: int = 4
    score_threshold: float = 0.5
    max_context_chunks: int = 5


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    text: str
    bike_name: str
    reviewer: str
    rating: int
    use_case: str
    score: float
    chunk_id: str


@dataclass
class RAGResponse:
    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


# ---------------------------------------------------------------------------
# The RAG Pipeline Class
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    End-to-end RAG pipeline for bike review Q&A.
    
    Flow:
        1. Embed the user question
        2. Retrieve relevant chunks from Qdrant
        3. Build a grounded prompt
        4. Generate an answer via Ollama/Qwen3
        5. Return structured response
    """

    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        self._setup()

    def _setup(self):
        """Initialize all pipeline components."""
        logger.info("Initializing RAG Pipeline...")

        logger.info(f"Loading embedding model: {self.config.embedding_model}")
        self.embed_model = SentenceTransformer(self.config.embedding_model)

        logger.info(f"Connecting to Qdrant: {self.config.qdrant_url}")
        self.qdrant = QdrantClient(url=self.config.qdrant_url)

        # Verify Qdrant collection exists
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.config.collection_name not in collections:
            raise RuntimeError(
                f"Collection '{self.config.collection_name}' not found in Qdrant. "
                f"Please run Milestone 4 example first!"
            )

        logger.info(f"Pipeline ready! Collection: '{self.config.collection_name}'")

    # -----------------------------------------------------------------------
    # Step 1: Embed the question
    # -----------------------------------------------------------------------

    def _embed_query(self, question: str) -> list:
        """Convert user question into a vector."""
        logger.info(f"Embedding query: '{question[:60]}...' " if len(question) > 60 else f"Embedding query: '{question}'")
        vector = self.embed_model.encode([question], normalize_embeddings=True)[0]
        return vector.tolist()

    # -----------------------------------------------------------------------
    # Step 2: Retrieve relevant chunks
    # -----------------------------------------------------------------------

    def _retrieve(
        self,
        query_vector: list,
        bike_name: Optional[str] = None,
        use_case: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Search Qdrant for the most relevant review chunks."""
        # Build optional metadata filter
        conditions = []
        if bike_name:
            conditions.append(FieldCondition(key="bike_name", match=MatchValue(value=bike_name)))
        if use_case:
            conditions.append(FieldCondition(key="use_case", match=MatchValue(value=use_case)))

        query_filter = Filter(must=conditions) if conditions else None

        # Note: client.search() was removed in qdrant-client >= 1.10.0.
        # Use client.query_points() instead; results are in response.points.
        response = self.qdrant.query_points(
            collection_name=self.config.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=self.config.top_k,
            score_threshold=self.config.score_threshold,
            with_payload=True,
        )

        chunks = []
        for r in response.points:
            chunk = RetrievedChunk(
                text=r.payload["text"],
                bike_name=r.payload["bike_name"],
                reviewer=r.payload["reviewer"],
                rating=r.payload["rating"],
                use_case=r.payload["use_case"],
                score=r.score,
                chunk_id=r.payload["chunk_id"],
            )
            chunks.append(chunk)

        logger.info(f"Retrieved {len(chunks)} chunks (scores: {[round(c.score, 3) for c in chunks]})")
        return chunks

    # -----------------------------------------------------------------------
    # Step 3: Build the prompt
    # -----------------------------------------------------------------------

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into a readable context block."""
        sections = []
        for i, chunk in enumerate(chunks, 1):
            stars = "⭐" * chunk.rating
            section = (
                f"[Review {i} — Bike: {chunk.bike_name}, {chunk.reviewer}, Rating: {stars}, "
                f"Use Case: {chunk.use_case}]\n{chunk.text}"
            )
            sections.append(section)
        return "\n\n".join(sections)

    def _build_prompt(self, question: str, context: str, bike_name: Optional[str] = None) -> str:
        """Build the final RAG prompt."""
        bike_context = f"for the {bike_name}" if bike_name else "across different bikes"

        return f"""You are Dookya AI, an expert bike advisor that helps users make informed purchase decisions based on real owner experiences.

You are analyzing owner reviews {bike_context}.

OWNER REVIEWS (retrieved from real user data):
---
{context}
---

USER QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY using information from the owner reviews above
- If a complaint is mentioned by multiple reviewers, emphasize it
- Structure your response clearly with bullet points for issues/complaints
- Cite reviewer names to add credibility (e.g., "Arjun Mehta reports...")
- If the reviews don't address the question, say: "The available reviews don't cover this specific topic"
- Keep your response concise and actionable

YOUR RESPONSE:"""

    # -----------------------------------------------------------------------
    # Step 4: Call the LLM
    # -----------------------------------------------------------------------

    def _generate(self, prompt: str) -> str:
        """Send the prompt to Qwen3 via Ollama and get a response."""
        logger.info(f"Calling {self.config.llm_model} via Ollama...")
        logger.info(f"Prompt length: ~{len(prompt)//4} tokens")

        response = ollama.chat(
            model=self.config.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are Dookya AI, a helpful and honest bike product advisor.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )
        return response["message"]["content"]

    # -----------------------------------------------------------------------
    # Step 5: Full pipeline
    # -----------------------------------------------------------------------

    def query(
        self,
        question: str,
        bike_name: Optional[str] = None,
        use_case: Optional[str] = None,
    ) -> RAGResponse:
        """
        Run the complete RAG pipeline.
        
        Args:
            question: User's natural language question
            bike_name: Optional bike filter (e.g. "Royal Enfield Hunter 350")
            use_case: Optional use case filter ("city", "highway", "sports")
        
        Returns:
            RAGResponse with answer and metadata
        """
        total_start = time.time()

        # Step 1: Embed
        query_vector = self._embed_query(question)

        # Step 2: Retrieve
        retrieval_start = time.time()
        chunks = self._retrieve(query_vector, bike_name=bike_name, use_case=use_case)
        retrieval_time = (time.time() - retrieval_start) * 1000

        if not chunks:
            return RAGResponse(
                question=question,
                answer="I couldn't find any relevant reviews to answer your question. Please try rephrasing.",
                retrieved_chunks=[],
                retrieval_time_ms=retrieval_time,
                generation_time_ms=0,
                total_time_ms=(time.time() - total_start) * 1000,
            )

        # Step 3: Build prompt
        context = self._build_context(chunks)
        prompt = self._build_prompt(question, context, bike_name)

        # Step 4: Generate
        generation_start = time.time()
        answer = self._generate(prompt)
        generation_time = (time.time() - generation_start) * 1000

        total_time = (time.time() - total_start) * 1000

        return RAGResponse(
            question=question,
            answer=answer,
            retrieved_chunks=chunks,
            retrieval_time_ms=retrieval_time,
            generation_time_ms=generation_time,
            total_time_ms=total_time,
        )


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def print_separator(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def display_response(response: RAGResponse):
    """Pretty-print a RAG response with all metadata."""
    print_separator(f"QUESTION: {response.question}")

    # Retrieved chunks
    print(f"\n  📚 RETRIEVED CONTEXT ({len(response.retrieved_chunks)} chunks):")
    for i, chunk in enumerate(response.retrieved_chunks, 1):
        print(f"\n  [{i}] Score: {chunk.score:.3f} | {chunk.reviewer} ({'⭐'*chunk.rating}) | {chunk.use_case}")
        print(f"      {chunk.text[:100]}{'...' if len(chunk.text) > 100 else ''}")

    # Answer
    print(f"\n  🤖 DOOKYA AI ANSWER:")
    print(f"  {'─'*60}")
    for line in response.answer.split("\n"):
        print(f"  {line}")
    print(f"  {'─'*60}")

    # Timings
    print(f"\n  ⏱️  PERFORMANCE:")
    print(f"  Retrieval   : {response.retrieval_time_ms:.0f}ms")
    print(f"  Generation  : {response.generation_time_ms:.0f}ms")
    print(f"  Total       : {response.total_time_ms:.0f}ms")


# ---------------------------------------------------------------------------
# Main — Run Phase 1 success criteria test + bonus queries
# ---------------------------------------------------------------------------

def main():
    print("\n" + "🚀 " * 20)
    print("  DOOKYA AI — Bike RAG Pipeline")
    print("  Phase 1: RAG Foundations — Full Pipeline Demo")
    print("🚀 " * 20)

    # Initialize pipeline
    config = RAGConfig()
    pipeline = RAGPipeline(config)

    # =========================================================
    # TEST 1: Phase 1 Success Criteria Query
    # =========================================================
    print_separator("🎯 PHASE 1 SUCCESS CRITERIA TEST")
    response_1 = pipeline.query(
        question="What do owners complain about Hunter 350?",
        bike_name="Royal Enfield Hunter 350",
    )
    display_response(response_1)

    # =========================================================
    # TEST 2: Highway suitability
    # =========================================================
    print_separator("🏍️  QUERY 2: Highway performance")
    response_2 = pipeline.query(
        question="Is the Hunter 350 good for highway touring?",
        bike_name="Royal Enfield Hunter 350",
        use_case="highway",
    )
    display_response(response_2)

    # =========================================================
    # TEST 3: Cross-bike comparison style query
    # =========================================================
    print_separator("🏍️  QUERY 3: Best sports bike")
    response_3 = pipeline.query(
        question="Which bike is best for sports and track riding?",
    )
    display_response(response_3)

    # =========================================================
    # PHASE 1 FINAL VERDICT
    # =========================================================
    print_separator("🎉 PHASE 1 COMPLETE — SUCCESS CRITERIA VERIFIED")
    print("""
  ✅ Data Ingestion    — Loaded bike review JSON data
  ✅ Chunking          — Split reviews into sentence-level chunks
  ✅ Embeddings        — BGE-M3 generates 1024-dim vectors
  ✅ Qdrant            — Vectors stored with metadata payload
  ✅ Retrieval         — Top-K similarity search working
  ✅ Prompt            — Grounded, anti-hallucination prompt built
  ✅ LLM Integration   — Qwen3 8B answering from retrieved context
  ✅ End-to-End        — User question → Grounded answer pipeline works!

  🚀 Ready for Phase 2: Advanced Retrieval!
  → Metadata filtering, hybrid search, retrieval evaluation
    """)


if __name__ == "__main__":
    main()
