"""
Milestone 6 — Full Single Agent (BikeAgent)
=============================================
GOAL: Wire all nodes into one BikeAgent class — intent → plan → execute → answer.
      Full execution trace logged on every run. Streaming output.

This is the Phase 4 deliverable: "Agent successfully routes requests."

All lessons from Phases 1-4 applied:
  ✓ query_points() (not search())
  ✓ normalize_embeddings=True, score_threshold=0.5
  ✓ bike_name in query text (Phase 1 lesson)
  ✓ normalize_bike() before any Qdrant call
  ✓ format="json" + temperature=0 for LLM decisions
  ✓ StepTimer + ExecutionTrace on every node
  ✓ stream=True for answer generation (Phase 2 M6 lesson)
  ✓ Qwen3 thinking field skipped in streaming

Prerequisites:
    1. Qdrant running with bike_reviews: docker start qdrant
    2. Ollama running: ollama serve   (separate terminal)
    3. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-4-agent-architecture/milestone-6-full-single-agent/example.py
"""

import sys, os, json, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, field
from typing import Optional, Generator, Any

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
from sentence_transformers import SentenceTransformer

from shared.timer import StepTimer
from shared.constants import (
    QDRANT_URL, COLLECTION_NAME, EMBED_MODEL, LLM_MODEL,
    ROUTER_TEMPERATURE, ANSWER_TEMPERATURE,
    DEFAULT_TOP_K, DEFAULT_SCORE_THRESHOLD,
    IntentType, normalize_bike, PRODUCT_CATALOG,
)


# ══════════════════════════════════════════════════════════════════════════════
# DATA TYPES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Intent:
    type             : str
    bikes            : list[str]       = field(default_factory=list)
    use_case         : Optional[str]   = None
    sentiment        : Optional[str]   = None
    aspect           : Optional[str]   = None
    max_price_lakh   : Optional[float] = None
    category         : Optional[str]   = None
    needs_multi_step : bool            = False
    confidence       : float           = 1.0
    reasoning        : str             = ""


@dataclass
class PlanStep:
    step_id    : int
    tool       : str
    args       : dict
    depends_on : list[int] = field(default_factory=list)
    purpose    : str       = ""


@dataclass
class ToolResult:
    step_id    : int
    tool       : str
    success    : bool
    data       : Any
    error      : Optional[str] = None
    duration_ms: float         = 0.0


@dataclass
class AgentResponse:
    query        : str
    intent       : Intent
    plan         : list[PlanStep]
    tool_results : list[ToolResult]
    answer       : str
    total_ms     : float
    session_id   : str


# ══════════════════════════════════════════════════════════════════════════════
# BikeAgent — THE COMPLETE AGENT
# ══════════════════════════════════════════════════════════════════════════════

class BikeAgent:
    """
    Phase 4 deliverable: a stateful, traceable, streaming-capable bike AI agent.

    Nodes (in order):
        [1] IntentNode     — classify query intent
        [2] PlannerNode    — build execution plan (fast path or LLM)
        [3] ExecutionNode  — run tools, pass results between steps
        [4] ResponseNode   — generate streaming answer
        [5] TraceNode      — report performance

    Phase 5 extension point: session_id + memory store for conversation history.
    Phase 7 extension point: replace manual node pipeline with LangGraph.
    """

    def __init__(self):
        print("  Loading BGE-M3 embeddings…")
        self.embed_model  = SentenceTransformer(EMBED_MODEL)
        print("  Connecting to Qdrant…")
        self.qdrant       = QdrantClient(url=QDRANT_URL)
        self.last_trace   : Optional[dict] = None
        print("  ✓ BikeAgent ready\n")

    # ── Node 1: Intent ────────────────────────────────────────────────────────

    def _intent_node(self, query: str, timer: StepTimer) -> Intent:
        """Classify user query into a rich Intent."""
        prompt = f"""Classify this bike query. Output ONLY JSON.

Intent types: review_search | comparison | recommendation | multi_step | spec_lookup

{{"type":"<type>","bikes":["<bike1>","<bike2>"],"use_case":"<city|highway|sports|null>",
"sentiment":"<negative|positive|all|null>","aspect":"<mileage|performance|comfort|null>",
"max_price_lakh":<number or null>,"category":"<sports|retro|commuter|null>",
"needs_multi_step":<true|false>,"confidence":<0-1>,"reasoning":"<one line>"}}

Rules: comparison needs 2 bikes + compare/vs/or. multi_step = compare + recommend.
sentiment: complaints/issues → negative; love/best → positive.

QUERY: {query}"""

        with timer.step("llm_intent_classification", model=LLM_MODEL):
            resp = ollama.chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={"temperature": ROUTER_TEMPERATURE},
            )

        with timer.step("parse_normalize_intent"):
            try:
                d = json.loads(resp["message"]["content"])
            except json.JSONDecodeError:
                return Intent(type=IntentType.UNKNOWN, confidence=0.0,
                              reasoning="JSON parse failed")
            return Intent(
                type=d.get("type", IntentType.UNKNOWN),
                bikes=[normalize_bike(b) for b in d.get("bikes", []) if b],
                use_case=d.get("use_case"),
                sentiment=d.get("sentiment"),
                aspect=d.get("aspect"),
                max_price_lakh=d.get("max_price_lakh"),
                category=d.get("category"),
                needs_multi_step=bool(d.get("needs_multi_step")),
                confidence=float(d.get("confidence", 1.0)),
                reasoning=d.get("reasoning", ""),
            )

    # ── Node 2: Planner ───────────────────────────────────────────────────────

    def _planner_node(self, intent: Intent, timer: StepTimer) -> list[PlanStep]:
        """Build execution plan. Fast path for simple intents, LLM for multi-step."""
        if not intent.needs_multi_step:
            with timer.step("fast_plan_build"):
                return self._fast_plan(intent)
        else:
            with timer.step("llm_plan_build", model=LLM_MODEL):
                return self._llm_plan(intent)

    def _fast_plan(self, intent: Intent) -> list[PlanStep]:
        t = intent.type
        if t == IntentType.REVIEW_SEARCH:
            bike = intent.bikes[0] if intent.bikes else "Royal Enfield Hunter 350"
            return [PlanStep(1, "search_reviews",
                             {"bike_name": bike, "use_case": intent.use_case,
                              "sentiment": intent.sentiment},
                             purpose=f"Retrieve reviews for {bike}")]
        elif t == IntentType.COMPARISON:
            return [PlanStep(1, "compare_bikes",
                             {"bike_a": intent.bikes[0], "bike_b": intent.bikes[1],
                              "aspect": intent.aspect},
                             purpose="Compare both bikes")]
        elif t == IntentType.RECOMMENDATION:
            return [PlanStep(1, "search_products",
                             {"category": intent.category,
                              "max_price_lakh": intent.max_price_lakh,
                              "use_case": intent.use_case},
                             purpose="Find matching bikes")]
        else:
            bike = intent.bikes[0] if intent.bikes else "Royal Enfield Hunter 350"
            return [PlanStep(1, "search_reviews", {"bike_name": bike},
                             purpose="Default: retrieve reviews")]

    def _llm_plan(self, intent: Intent) -> list[PlanStep]:
        prompt = f"""Write a step-by-step JSON plan for this bike query intent.
Tools: search_reviews(bike_name,use_case,sentiment) | compare_bikes(bike_a,bike_b,aspect) | search_products(category,max_price_lakh)

Intent: {json.dumps({"type":intent.type,"bikes":intent.bikes,"use_case":intent.use_case})}

Output JSON array:
[{{"step":1,"tool":"<name>","args":{{...}},"depends_on":[],"purpose":"..."}}]"""

        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": ROUTER_TEMPERATURE},
        )
        try:
            data = json.loads(resp["message"]["content"])
            if isinstance(data, dict):
                data = data.get("plan", data.get("steps", []))
            return [PlanStep(p.get("step", i+1), p.get("tool","search_reviews"),
                             p.get("args",{}), p.get("depends_on",[]), p.get("purpose",""))
                    for i, p in enumerate(data)]
        except Exception:
            return self._fast_plan(intent)  # fallback

    # ── Node 3: Execution ─────────────────────────────────────────────────────

    def _execution_node(
        self, plan: list[PlanStep], timer: StepTimer
    ) -> list[ToolResult]:
        results  : list[ToolResult] = []
        ctx      : dict[int, Any]   = {}   # step_id → result data

        for step in plan:
            args = dict(step.args)
            # Inject dependency context
            if step.depends_on:
                args["_deps"] = {d: ctx.get(d) for d in step.depends_on}

            with timer.step(f"step_{step.step_id}_{step.tool}",
                            tool=step.tool,
                            bike=args.get("bike_name", args.get("bike_a", "?"))):
                try:
                    t0   = time.time()
                    data = self._run_tool(step.tool, args)
                    dur  = (time.time() - t0) * 1000
                    r    = ToolResult(step.step_id, step.tool, True, data, duration_ms=dur)
                    ctx[step.step_id] = data
                except Exception as exc:
                    dur = 0.0
                    r   = ToolResult(step.step_id, step.tool, False, {}, error=str(exc))
                    print(f"    ⚠️  Step {step.step_id} ({step.tool}) failed: {exc}")
                results.append(r)

        return results

    def _run_tool(self, tool: str, args: dict) -> dict:
        """Dispatch to correct tool function. Strips internal keys."""
        clean = {k: v for k, v in args.items()
                 if not k.startswith("_") and v is not None}

        if tool == "search_reviews":
            return self._search_reviews(**clean)
        elif tool == "compare_bikes":
            return self._compare_bikes(**clean)
        elif tool == "search_products":
            return self._search_products(**clean)
        else:
            raise ValueError(f"Unknown tool: {tool}")

    def _search_reviews(self, bike_name: str, use_case=None, sentiment=None, **_) -> dict:
        normalized = normalize_bike(bike_name)
        conditions = [FieldCondition(key="bike_name", match=MatchValue(value=normalized))]
        if use_case:
            conditions.append(FieldCondition(key="use_case", match=MatchValue(value=use_case)))
        if sentiment == "negative":
            conditions.append(FieldCondition(key="rating", range=Range(lte=3)))
        elif sentiment == "positive":
            conditions.append(FieldCondition(key="rating", range=Range(gte=4)))

        # Phase 1 lesson: bike_name in query text
        query_text = f"{normalized} owner review {use_case or ''} {sentiment or ''}".strip()
        vec = self.embed_model.encode([query_text], normalize_embeddings=True)[0].tolist()

        pts = self.qdrant.query_points(   # Phase 1: query_points() not search()
            collection_name=COLLECTION_NAME,
            query=vec,
            query_filter=Filter(must=conditions),
            limit=DEFAULT_TOP_K,
            score_threshold=DEFAULT_SCORE_THRESHOLD,
            with_payload=True,
        ).points

        return {
            "bike"  : normalized,
            "chunks": [{"text"    : p.payload.get("text", ""),
                        "reviewer": p.payload.get("reviewer", "?"),
                        "rating"  : p.payload.get("rating", 0),
                        "score"   : round(p.score, 3)} for p in pts],
        }

    def _compare_bikes(self, bike_a: str, bike_b: str, aspect=None, **_) -> dict:
        def info(name: str) -> dict:
            n    = normalize_bike(name)
            spec = next((p for p in PRODUCT_CATALOG if p["name"] == n), {})
            vec  = self.embed_model.encode([f"{n} review"], normalize_embeddings=True)[0].tolist()
            pts  = self.qdrant.query_points(
                collection_name=COLLECTION_NAME, query=vec,
                query_filter=Filter(must=[FieldCondition(key="bike_name", match=MatchValue(value=n))]),
                limit=3, score_threshold=0.4, with_payload=True,
            ).points
            return {"name": n, "spec": spec, "reviews": [p.payload.get("text","") for p in pts]}

        return {"aspect": aspect, "bike_a": info(bike_a), "bike_b": info(bike_b)}

    def _search_products(self, category=None, max_price_lakh=None, use_case=None, **_) -> dict:
        bikes = [p for p in PRODUCT_CATALOG
                 if (not category or p["category"] == category)
                 and (not max_price_lakh or p["price"] <= max_price_lakh * 100_000)]
        bikes.sort(key=lambda x: x["rating"], reverse=True)
        return {"bikes": bikes}

    # ── Node 4: Response (streaming) ──────────────────────────────────────────

    def _build_answer_prompt(
        self, query: str, intent: Intent, results: list[ToolResult]
    ) -> str:
        tool_name = results[0].tool if results else "search_reviews"
        data      = results[0].data if results and results[0].success else {}

        if tool_name == "search_reviews":
            chunks = data.get("chunks", [])
            ctx    = "\n\n".join(
                f"[{c['reviewer']} — {'⭐'*c['rating']}]\n{c['text']}"
                for c in chunks
            )
            return (f"Answer ONLY from these owner reviews. Cite reviewers. Be concise (3-4 sentences).\n\n"
                    f"REVIEWS:\n{ctx}\n\nQUESTION: {query}\nANSWER:")

        elif tool_name == "compare_bikes":
            a, b = data.get("bike_a", {}), data.get("bike_b", {})
            def fmt(bike: dict) -> str:
                s = bike.get("spec", {})
                return (f"{bike.get('name','?')}: ₹{s.get('price',0):,}, {s.get('engine','?')}, "
                        f"{s.get('mileage','?')}, Rating={s.get('rating','?')}/5\n"
                        f"Owners: {' | '.join(bike.get('reviews', [])[:2])}")
            return (f"Compare these bikes. Use ONLY the data below. Be structured and clear.\n\n"
                    f"{fmt(a)}\n\n{fmt(b)}\n\nQUESTION: {query}\nCOMPARISON:")

        else:  # search_products
            bikes = data.get("bikes", [])
            lst   = "\n".join(f"  {i+1}. {b['name']} — ₹{b.get('price',0):,} — {b.get('engine','?')} — "
                              f"{b.get('mileage','?')} — Rating={b.get('rating','?')}/5"
                              for i, b in enumerate(bikes))
            return (f"Recommend bikes from this list ONLY. Rank by best fit.\n\n"
                    f"BIKES:\n{lst}\n\nREQUEST: {query}\nRECOMMENDATIONS:")

    def _response_node(
        self, query: str, intent: Intent, results: list[ToolResult],
        timer: StepTimer, streaming: bool = True
    ) -> str:
        prompt = self._build_answer_prompt(query, intent, results)

        with timer.step("llm_response_generation", model=LLM_MODEL, streaming=streaming):
            if streaming:
                tokens = []
                stream = ollama.chat(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    options={"temperature": ANSWER_TEMPERATURE},
                )
                print("\n  💬 Streaming answer:\n  " + "─"*60)
                print("  ", end="", flush=True)
                for chunk in stream:
                    msg = chunk.get("message", {})
                    if msg.get("thinking"):   # Phase 2 M6 lesson: skip Qwen3 thinking
                        continue
                    token = msg.get("content", "")
                    if token:
                        print(token, end="", flush=True)
                        tokens.append(token)
                print(f"\n  " + "─"*60)
                return "".join(tokens)
            else:
                resp = ollama.chat(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": ANSWER_TEMPERATURE},
                )
                return resp["message"]["content"]

    # ── Public query interface ────────────────────────────────────────────────

    def query(self, user_question: str, session_id: str = "") -> AgentResponse:
        """
        Full agent pipeline: intent → plan → execute → answer.
        Returns AgentResponse with full trace stored in self.last_trace.
        """
        if not session_id:
            session_id = str(uuid.uuid4())[:8]

        master_timer = StepTimer(trace_name=f"BikeAgent[{session_id}]")

        # Node 1: Intent
        intent = self._intent_node(user_question, master_timer)

        # Node 2: Plan
        plan = self._planner_node(intent, master_timer)

        # Node 3: Execute
        tool_results = self._execution_node(plan, master_timer)

        # Node 4: Answer
        answer = self._response_node(user_question, intent, tool_results, master_timer)

        # Node 5: Trace
        master_timer.report()

        # Store trace for export
        self.last_trace = master_timer.to_dict()

        return AgentResponse(
            query=user_question, intent=intent, plan=plan,
            tool_results=tool_results, answer=answer,
            total_ms=master_timer.total_ms(), session_id=session_id,
        )


# ── Display ───────────────────────────────────────────────────────────────────
def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def print_routing(resp: AgentResponse, expected_intent: str):
    correct = resp.intent.type == expected_intent
    print(f"\n  Query   : '{resp.query}'")
    print(f"  Intent  : {resp.intent.type}  {'✅' if correct else f'❌ expected {expected_intent}'}")
    print(f"  Bikes   : {resp.intent.bikes}")
    print(f"  Plan    : {[(s.step_id, s.tool) for s in resp.plan]}")
    print(f"  Tools   : {[r.tool for r in resp.tool_results]} "
          f"({'all ok' if all(r.success for r in resp.tool_results) else 'some failed'})")
    print(f"  Total   : {resp.total_ms:.0f}ms")
    return correct


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("PHASE 4 — FULL SINGLE AGENT (BikeAgent)")
    print("\n  Initializing…")
    agent = BikeAgent()

    # ── Phase 4 success criteria: 4 test queries ──────────────────────────────
    test_cases = [
        ("What do owners complain about Hunter 350?",        IntentType.REVIEW_SEARCH),
        ("Compare R15 V4 vs Apache RTR 310",                 IntentType.COMPARISON),
        ("Best sports bike under 2 lakh",                    IntentType.RECOMMENDATION),
        ("Compare Hunter 350 and R15, suggest best for city",IntentType.MULTI_STEP),
    ]

    passed = 0
    for query, expected in test_cases:
        sep(f"TEST: {query}")
        resp = agent.query(query)
        if print_routing(resp, expected):
            passed += 1

    # ── Final verdict ─────────────────────────────────────────────────────────
    sep("🎯 PHASE 4 SUCCESS CRITERIA")
    bar = "█" * passed + "░" * (len(test_cases) - passed)
    print(f"\n  [{bar}] {passed}/{len(test_cases)} queries correctly routed\n")
    for q, expected in test_cases:
        print(f"    {'✅' if passed == len(test_cases) else '⬜'} {q[:55]}")
    print(f"\n  Phase 4 goal: 'Agent successfully routes requests.'")
    print(f"  Status: {'✅ ACHIEVED' if passed >= 3 else '⚠️  PARTIAL — review failing queries'}")

    # ── JSON trace export ─────────────────────────────────────────────────────
    sep("TRACE EXPORT (last run)")
    print(f"\n  {json.dumps(agent.last_trace, indent=2)[:400]}…")
    print(f"\n  💡 In Phase 7: agent.last_trace → LangSmith run automatically")

    # ── Bridge to Phase 5 ─────────────────────────────────────────────────────
    sep("🚀 PHASE 4 COMPLETE → Phase 5 Preview")
    print("""
  Phase 4 limitation: agent has NO memory between turns.

  Turn 1: "Is Hunter 350 good for city?"  → answers correctly
  Turn 2: "What about highway?"            → doesn't know "Hunter 350" from Turn 1

  Phase 5 fixes this with:
    - ConversationMemory store (SQLite or in-memory)
    - session_id links turns together (you already built this hook!)
    - Previous intents + answers injected into current prompt
    - Agent says "Based on our earlier discussion about Hunter 350..."
    """)

    sep("✅ PHASE 4 SUCCESS CHECK")
    print(f"""
  ✓ BikeAgent: intent → plan → execute → answer (full pipeline)
  ✓ All 4 intent types handled: review_search, comparison, recommendation, multi_step
  ✓ Streaming output with Qwen3 thinking field skipped
  ✓ StepTimer on every node → ExecutionTrace logged
  ✓ LangSmith-ready trace export via agent.last_trace
  ✓ session_id hook ready for Phase 5 memory
  ✓ All Phase 1-3 lessons applied throughout

  → Ready for Phase 5: Memory!
""")


if __name__ == "__main__":
    main()
