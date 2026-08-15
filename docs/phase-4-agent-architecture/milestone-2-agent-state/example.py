"""
Milestone 2 — Agent State
===========================
GOAL: Design and use AgentState — the typed dataclass that carries ALL
      information through an agent's execution. Understand the state machine
      pattern that LangGraph implements formally in Phase 7.

Lessons applied:
  ✓ StepTimer on every node
  ✓ normalize_bike() for all bike names
  ✓ Append-only state (no data loss)
  ✓ Error state as first-class citizen

Prerequisites:
    1. Ollama running: ollama serve   (separate terminal)
    2. qwen3:8b pulled: ollama pull qwen3:8b
    ✔ All packages installed in pipenv

Run from the project root:
    pipenv run python docs/phase-4-agent-architecture/milestone-2-agent-state/example.py
"""

import sys, os, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, field
from typing import Optional, Any

from shared.timer import StepTimer, StepRecord
from shared.constants import IntentType, normalize_bike


# ── Sub-types ─────────────────────────────────────────────────────────────────

@dataclass
class Intent:
    """Classified user intent (from M1)."""
    type             : str
    bikes            : list[str]         = field(default_factory=list)
    use_case         : Optional[str]     = None
    sentiment        : Optional[str]     = None
    aspect           : Optional[str]     = None
    max_price_lakh   : Optional[float]   = None
    category         : Optional[str]     = None
    needs_multi_step : bool              = False
    confidence       : float             = 1.0
    reasoning        : str               = ""


@dataclass
class PlanStep:
    """A single step in the agent's execution plan."""
    step_id    : int
    tool       : str              # which tool to call
    args       : dict             # arguments for the tool
    depends_on : list[int]        = field(default_factory=list)  # step_ids this depends on
    description: str              = ""


@dataclass
class ToolResult:
    """Output from a tool execution."""
    step_id    : int
    tool       : str
    success    : bool
    data       : Any              # the actual result
    error      : Optional[str]   = None
    duration_ms: float            = 0.0


# ── Core AgentState ───────────────────────────────────────────────────────────

@dataclass
class AgentState:
    """
    The agent's complete execution context.
    Every node reads FROM and writes TO this state.
    This is the mental model behind LangGraph's TypedDict state.

    Design rules:
      1. Append-only: nodes add, never delete
      2. All timing goes into execution_trace
      3. Error is a field, not an exception (fail gracefully)
      4. session_id enables future memory (Phase 5)
    """
    # ── Inputs ──────────────────────────────────────────────
    raw_query  : str
    session_id : str               = field(default_factory=lambda: str(uuid.uuid4())[:8])
    created_at : float             = field(default_factory=time.time)

    # ── After IntentNode ──────────────────────────────────────
    intent     : Optional[Intent]  = None

    # ── After PlannerNode ─────────────────────────────────────
    plan       : list[PlanStep]    = field(default_factory=list)

    # ── After ExecutionNode ───────────────────────────────────
    tool_results    : list[ToolResult] = field(default_factory=list)
    execution_trace : list[dict]       = field(default_factory=list)  # StepTimer records

    # ── After ResponseNode ────────────────────────────────────
    final_answer : Optional[str]   = None

    # ── Error handling ────────────────────────────────────────
    error        : Optional[str]   = None
    failed_step  : Optional[str]   = None  # which node failed

    @property
    def has_error(self) -> bool:
        return self.error is not None

    @property
    def total_ms(self) -> float:
        return (time.time() - self.created_at) * 1000

    def add_trace(self, timer: StepTimer):
        """Record timing data from a StepTimer into state."""
        self.execution_trace.extend(timer.to_dict()["steps"])

    def get_tool_result(self, tool: str) -> Optional[ToolResult]:
        """Get the result of a specific tool from state."""
        return next((r for r in self.tool_results if r.tool == tool), None)

    def print_summary(self):
        """Print a human-readable state summary."""
        print(f"\n  📋 AgentState[{self.session_id}]")
        print(f"     Query         : '{self.raw_query}'")
        print(f"     Intent        : {self.intent.type if self.intent else 'not yet classified'}")
        if self.intent and self.intent.bikes:
            print(f"     Bikes         : {self.intent.bikes}")
        print(f"     Plan steps    : {len(self.plan)}")
        print(f"     Tools run     : {[r.tool for r in self.tool_results]}")
        print(f"     Has answer    : {'✅' if self.final_answer else '⏳ not yet'}")
        print(f"     Error         : {self.error or 'none'}")
        print(f"     Total so far  : {self.total_ms:.0f}ms")


# ── Simulated Nodes ───────────────────────────────────────────────────────────
# These are lightweight stubs — full implementations come in M3-M6

def intent_node(state: AgentState) -> AgentState:
    """
    Node 1: Classify intent from raw_query.
    Simulated here — real LLM call in M1.
    """
    timer = StepTimer("intent_node")

    with timer.step("classify_intent"):
        # Simulated classification (would call classify_intent() from M1)
        query = state.raw_query.lower()
        if " vs " in query or "compare" in query:
            intent_type = IntentType.COMPARISON
            bikes = [normalize_bike("R15 V4"), normalize_bike("Apache RTR 310")]
            multi = False
        elif "complain" in query or "problem" in query or "issue" in query:
            intent_type = IntentType.REVIEW_SEARCH
            bikes = [normalize_bike("Hunter 350")]
            multi = False
        elif "best" in query or "recommend" in query or "suggest" in query:
            intent_type = IntentType.RECOMMENDATION
            bikes = []
            multi = False
        elif "then" in query or "also" in query:
            intent_type = IntentType.MULTI_STEP
            bikes = [normalize_bike("R15"), normalize_bike("Apache")]
            multi = True
        else:
            intent_type = IntentType.REVIEW_SEARCH
            bikes = [normalize_bike("Hunter 350")]
            multi = False

        time.sleep(0.02)  # simulate LLM latency

    state.intent = Intent(
        type=intent_type,
        bikes=bikes,
        needs_multi_step=multi,
        confidence=0.88,
        reasoning=f"Simulated: detected {intent_type} from query keywords",
    )
    state.add_trace(timer)
    return state


def planner_node(state: AgentState) -> AgentState:
    """
    Node 2: Build execution plan from intent.
    Full implementation in M3.
    """
    timer = StepTimer("planner_node")

    with timer.step("build_plan"):
        time.sleep(0.01)  # simulated planning
        intent = state.intent

        if intent.type == IntentType.REVIEW_SEARCH:
            state.plan = [
                PlanStep(1, "search_reviews",
                         {"bike_name": intent.bikes[0] if intent.bikes else "unknown",
                          "sentiment": intent.sentiment},
                         description="Retrieve owner reviews"),
            ]
        elif intent.type == IntentType.COMPARISON:
            state.plan = [
                PlanStep(1, "compare_bikes",
                         {"bike_a": intent.bikes[0], "bike_b": intent.bikes[1]},
                         description="Fetch specs + reviews for both bikes"),
            ]
        elif intent.type == IntentType.MULTI_STEP:
            state.plan = [
                PlanStep(1, "compare_bikes",
                         {"bike_a": intent.bikes[0], "bike_b": intent.bikes[1]},
                         description="Step 1: compare bikes"),
                PlanStep(2, "filter_by_use_case",
                         {"use_case": intent.use_case or "city"},
                         depends_on=[1],
                         description="Step 2: filter for city use"),
                PlanStep(3, "generate_recommendation",
                         {},
                         depends_on=[1, 2],
                         description="Step 3: recommend winner"),
            ]
        else:
            state.plan = [
                PlanStep(1, "search_products",
                         {"category": intent.category, "max_price_lakh": intent.max_price_lakh},
                         description="Search product catalog"),
            ]

    state.add_trace(timer)
    return state


def execution_node(state: AgentState) -> AgentState:
    """
    Node 3: Execute each plan step, store results.
    Full implementation in M4.
    """
    timer = StepTimer("execution_node")

    for step in state.plan:
        with timer.step(f"execute_{step.tool}", **step.args):
            time.sleep(0.05)  # simulate tool call
            result = ToolResult(
                step_id=step.step_id,
                tool=step.tool,
                success=True,
                data={"simulated": f"results from {step.tool}", "args": step.args},
                duration_ms=50.0,
            )
            state.tool_results.append(result)

    state.add_trace(timer)
    return state


def response_node(state: AgentState) -> AgentState:
    """
    Node 4: Generate final answer from tool results.
    Full implementation in M6.
    """
    timer = StepTimer("response_node")

    with timer.step("generate_answer"):
        time.sleep(0.3)  # simulate LLM generation
        tools_ran = [r.tool for r in state.tool_results]
        state.final_answer = (
            f"[Simulated Answer]\n"
            f"Based on {len(state.tool_results)} tool(s) run ({', '.join(tools_ran)}),\n"
            f"here is the answer to: '{state.raw_query}'"
        )

    state.add_trace(timer)
    return state


# ── Separator ─────────────────────────────────────────────────────────────────
def sep(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    sep("MILESTONE 2 — AGENT STATE")
    print("""
  Goal: understand how state flows through an agent.
  All nodes operate on ONE shared AgentState object.
    """)

    test_queries = [
        "What do owners complain about Hunter 350?",
        "Compare R15 V4 vs Apache RTR 310",
        "Compare R15 vs Apache, then tell me which is better for city",
    ]

    for query in test_queries:
        sep(f"QUERY: {query}")

        # ── Create initial state ──────────────────────────────────────────────
        state = AgentState(raw_query=query)
        print(f"\n  📌 Initial state created")
        state.print_summary()

        # ── Node 1: Intent ────────────────────────────────────────────────────
        print(f"\n  ▶ Running IntentNode…")
        state = intent_node(state)
        print(f"     Intent: {state.intent.type} | Multi-step: {state.intent.needs_multi_step}")
        print(f"     Bikes : {state.intent.bikes}")

        # ── Node 2: Planner ───────────────────────────────────────────────────
        print(f"\n  ▶ Running PlannerNode…")
        state = planner_node(state)
        print(f"     Plan ({len(state.plan)} steps):")
        for step in state.plan:
            deps = f"[depends: {step.depends_on}]" if step.depends_on else ""
            print(f"     Step {step.step_id}: {step.tool}({step.args}) {deps}")

        # ── Node 3: Execution ─────────────────────────────────────────────────
        print(f"\n  ▶ Running ExecutionNode…")
        state = execution_node(state)
        print(f"     Ran {len(state.tool_results)} tool(s):")
        for r in state.tool_results:
            print(f"     {'✅' if r.success else '❌'} {r.tool} ({r.duration_ms:.0f}ms)")

        # ── Node 4: Response ──────────────────────────────────────────────────
        print(f"\n  ▶ Running ResponseNode…")
        state = response_node(state)

        # ── Full state dump ───────────────────────────────────────────────────
        sep(f"FINAL STATE — {query[:40]}…")
        state.print_summary()

        # ── Timing trace ──────────────────────────────────────────────────────
        print(f"\n  ⏱️  Execution Trace from state:")
        for step in state.execution_trace:
            speed = "🟢" if step["duration_ms"] < 200 else ("🟡" if step["duration_ms"] < 2000 else "🔴")
            print(f"     {speed} {step['name']:<35} {step['duration_ms']:>8.0f}ms")
        print(f"     {'─'*55}")
        print(f"       {'TOTAL (wall clock)':<35} {state.total_ms:>8.0f}ms")

    # ── Error state demo ──────────────────────────────────────────────────────
    sep("ERROR STATE: Graceful Failure")
    state = AgentState(raw_query="Is Hunter 350 good for city?")
    state = intent_node(state)

    # Simulate a tool failure
    state.error = "Qdrant connection timeout after 5000ms"
    state.failed_step = "execution_node"
    state.final_answer = "I encountered an issue retrieving reviews. Please try again."

    print(f"\n  State after simulated failure:")
    state.print_summary()
    print(f"\n  ✅ Error is a field, not an exception — agent can recover gracefully")
    print(f"     failed_step = '{state.failed_step}'")
    print(f"     error       = '{state.error}'")

    # ── LangGraph preview ─────────────────────────────────────────────────────
    sep("👀 PREVIEW: This IS LangGraph (Phase 7)")
    print("""
  What we built manually:
    state = AgentState(raw_query=query)
    state = intent_node(state)
    state = planner_node(state)
    state = execution_node(state)
    state = response_node(state)

  What LangGraph does automatically:
    graph = StateGraph(AgentState)
    graph.add_node("intent",    intent_node)
    graph.add_node("planner",   planner_node)
    graph.add_node("executor",  execution_node)
    graph.add_node("response",  response_node)
    graph.add_edge("intent", "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "response")
    result = graph.invoke({"raw_query": query})

  Same mental model — LangGraph just adds routing, loops, and streaming.
    """)

    sep("✅ SUCCESS CHECK")
    print("""
  ✓ AgentState carries: query, intent, plan, results, answer, errors, timing
  ✓ Each node reads FROM and writes TO the same state (no data loss)
  ✓ execution_trace records every step's timing in state
  ✓ Error is a first-class field — graceful failure, no exceptions
  ✓ Pattern directly maps to LangGraph TypedDict (Phase 7)

  → Ready for Milestone 3: Planning Node!
""")


if __name__ == "__main__":
    main()
