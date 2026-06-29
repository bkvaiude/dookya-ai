"""
shared/timer.py
================
StepTimer — execution time logger for every agent step.
Used by ALL Phase 4 milestones. Copy this pattern into your production code.

Design goal: measure and surface bottlenecks BEFORE LangSmith arrives (Phase 7).

Usage:
    from shared.timer import StepTimer

    timer = StepTimer(trace_name="my_pipeline")

    with timer.step("embed_query"):
        vec = model.encode(query)

    with timer.step("qdrant_retrieve"):
        results = client.query_points(...)

    timer.report()
"""

import time
import contextlib
from dataclasses import dataclass, field
from typing import Any


# ── Step record ────────────────────────────────────────────────────────────────
@dataclass
class StepRecord:
    name       : str
    start_time : float
    end_time   : float   = 0.0
    metadata   : dict    = field(default_factory=dict)
    error      : str     = ""

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000

    @property
    def success(self) -> bool:
        return not self.error


# ── Main timer class ───────────────────────────────────────────────────────────
class StepTimer:
    """
    Lightweight execution tracer.

    Records the duration of named steps and reports them in a
    human-readable table after the pipeline completes.

    In Phase 7 this becomes a LangSmith trace — same pattern, richer tooling.
    """

    def __init__(self, trace_name: str = "pipeline"):
        self.trace_name  = trace_name
        self.steps       : list[StepRecord] = []
        self._wall_start = time.time()

    @contextlib.contextmanager
    def step(self, name: str, **metadata):
        """
        Context manager that times a named step.

        Example:
            with timer.step("qdrant_retrieve", top_k=5, filter="hunter_350"):
                results = client.query_points(...)
        """
        record = StepRecord(name=name, start_time=time.time(), metadata=metadata)
        self.steps.append(record)
        try:
            yield record
            record.end_time = time.time()
        except Exception as exc:
            record.end_time = time.time()
            record.error = str(exc)
            raise

    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.steps)

    def report(self, show_metadata: bool = False) -> str:
        """Print a formatted timing table. Returns the table as a string."""
        total = self.total_ms()
        wall  = (time.time() - self._wall_start) * 1000

        # Column widths
        name_w = max(len(s.name) for s in self.steps) + 2 if self.steps else 20
        name_w = max(name_w, 20)

        header = f"\n  ┌{'─'*(name_w+2)}┬{'─'*12}┬{'─'*10}┬{'─'*8}┐"
        title  = f"  │ {'Step':<{name_w}} │ {'Time':>10} │ {'% Total':>8} │ {'Status':>6} │"
        divid  = f"  ├{'─'*(name_w+2)}┼{'─'*12}┼{'─'*10}┼{'─'*8}┤"
        footer = f"  └{'─'*(name_w+2)}┴{'─'*12}┴{'─'*10}┴{'─'*8}┘"

        rows = []
        for s in self.steps:
            pct    = (s.duration_ms / total * 100) if total > 0 else 0
            status = "✅ ok" if s.success else "❌ err"
            bar    = _speed_bar(s.duration_ms)
            rows.append(
                f"  │ {s.name:<{name_w}} │ {s.duration_ms:>9.0f}ms │ {pct:>7.1f}% │ {status:>6} │"
            )
            if show_metadata and s.metadata:
                for k, v in s.metadata.items():
                    rows.append(f"  │   {k}={v!r:<{name_w-3}} │ {'':>10} │ {'':>8} │ {'':>6} │")

        total_row = (
            f"  │ {'TOTAL':<{name_w}} │ {total:>9.0f}ms │ {'100.0%':>8} │ {'':>6} │"
        )
        wall_row  = (
            f"  │ {'Wall clock':<{name_w}} │ {wall:>9.0f}ms │ {'':>8} │ {'':>6} │"
        )

        table = "\n".join([
            f"\n  ⏱️  EXECUTION TRACE — {self.trace_name}",
            header, title, divid,
            *rows,
            divid, total_row, wall_row,
            footer,
        ])

        # Slowest step callout
        if self.steps:
            slowest = max(self.steps, key=lambda s: s.duration_ms)
            pct = slowest.duration_ms / total * 100 if total > 0 else 0
            table += f"\n  🐢 Bottleneck: '{slowest.name}' ({slowest.duration_ms:.0f}ms — {pct:.0f}% of total)"
            if slowest.duration_ms > 30_000:
                table += "\n     → LLM generation: expected on local CPU/GPU. Use streaming to improve UX."
            elif slowest.duration_ms > 5_000:
                table += "\n     → Consider: model quantization or smaller model (qwen3:4b)"
            elif slowest.duration_ms > 500:
                table += "\n     → Consider: caching this step if inputs are repeated"
            else:
                table += "\n     → Looks fast! ✅"

        print(table)
        return table

    def get(self, name: str) -> StepRecord | None:
        """Retrieve a step record by name."""
        return next((s for s in self.steps if s.name == name), None)

    def to_dict(self) -> dict:
        """Export trace as dict — useful for logging to file or future LangSmith."""
        return {
            "trace_name": self.trace_name,
            "steps": [
                {
                    "name"       : s.name,
                    "duration_ms": round(s.duration_ms, 2),
                    "success"    : s.success,
                    "error"      : s.error,
                    "metadata"   : s.metadata,
                }
                for s in self.steps
            ],
            "total_ms": round(self.total_ms(), 2),
        }


def _speed_bar(ms: float) -> str:
    """Visual indicator: green=fast, yellow=medium, red=slow."""
    if ms < 200:    return "🟢"
    elif ms < 2000: return "🟡"
    elif ms < 15000:return "🟠"
    else:            return "🔴"


# ── Demo ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time

    print("Demo: StepTimer usage\n")
    timer = StepTimer(trace_name="demo_pipeline")

    with timer.step("intent_classification", model="qwen3:8b"):
        time.sleep(0.05)   # simulated LLM call

    with timer.step("normalize_bike_name"):
        time.sleep(0.001)  # fast lookup

    with timer.step("qdrant_retrieve", top_k=5, filter="hunter_350"):
        time.sleep(0.08)   # simulated Qdrant call

    with timer.step("bge_m3_embed"):
        time.sleep(0.03)   # GPU embedding

    with timer.step("llm_response_generation", model="qwen3:8b", tokens=120):
        time.sleep(1.2)    # simulated generation (much longer on real hardware)

    timer.report(show_metadata=True)
    print("\n  Dict export (for file logging):")
    import json
    print("  " + json.dumps(timer.to_dict(), indent=2)[:300] + "…")
