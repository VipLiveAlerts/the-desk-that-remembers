"""Demo entry point — the 5-minute video walks through exactly this script.

1. Seed the desk (rules, findings, a recorded past mistake).
2. Research ingests fresh market events (live CoinGecko/Yahoo when
   reachable, bundled fixtures otherwise — source labeled either way).
3. Desk makes a call: research -> risk -> alert over one shared memory,
   alert cited to memory ids.
4. A rule-breaking proposal gets vetoed — deterministically, from shared
   memory, with the rule and the past mistake cited.
5. "Why did the desk do that?" answered from the decision trace alone.
6. Learning loop: outcome written back, linked to the trace.
7. Benchmark: context-stuffing vs engineered retrieval (v1 smoke numbers;
   submission numbers come from ``--v2``).

Runs with zero API keys (mock memory + extractive model stub). Set
MEKO_API_KEY and MEKO_DATAPACK_ID to run the identical flow on Meko Cloud.
``--deterministic`` pins ids and clocks so output is byte-identical across
runs (used by tests and for rehearsing the video). ``--offline`` forces
fixture market data.
"""

from __future__ import annotations

import argparse
import itertools
import time as time_module
import uuid as uuid_module

from .agents import FinanceDesk
from .benchmark import run as run_benchmark
from .benchmark import seed_desk
from .marketdata import MarketData
from .memory import default_memory


def _pin_determinism() -> None:
    counter = itertools.count(1)

    class _FakeUUID:
        def __init__(self, n: int) -> None:
            self.hex = f"{n:012x}" + "0" * 20

    uuid_module.uuid4 = lambda: _FakeUUID(next(counter))  # type: ignore[assignment]
    fixed = itertools.count(1_764_000_000.0, 60.0)
    time_module.time = lambda: next(fixed)  # type: ignore[assignment]


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deterministic", action="store_true",
                        help="pin ids/clocks for byte-identical output")
    parser.add_argument("--offline", action="store_true",
                        help="force fixture market data (no live fetch)")
    args = parser.parse_args(argv)
    if args.deterministic:
        _pin_determinism()

    out: list[str] = []

    def emit(text: str = "") -> None:
        out.append(text)
        print(text)

    memory = default_memory()
    market = MarketData(allow_live=not args.offline)
    desk = FinanceDesk(memory, market=market)
    seed_desk(memory)
    desk.add_rule("Never chase NVDA after a double-digit day. "
                  "Recorded mistake, October.")
    desk.record_mistake(
        "NVDA", "chased momentum after a double-digit day twice in October; "
                "both entries underwater within a week.")

    emit("== Research ingests fresh market events ==")
    for ticker in ("AVGO", "BTC"):
        event = market.event(ticker)
        mem_id = desk.research.ingest_event(event)
        emit(f"  {ticker}: ${event.price:,.2f} via {event.source} "
             f"-> mem:{mem_id}")

    emit("\n== Desk makes a call (research -> risk -> alert, one shared memory) ==")
    call = desk.make_call("AVGO", "Buy AVGO momentum after guidance raise",
                          verdict="WATCH")
    emit(call.alert_text)

    emit("\n== Risk vetoes a rule-breaking proposal ==")
    veto = desk.make_call("NVDA", "Chase NVDA up 16% today", verdict="BUY")
    emit(veto.alert_text)

    emit("\n== Why did the desk do that? (trace replay) ==")
    emit(desk.explain(call.trace_id))

    emit("\n== Learning loop: outcome written back for future calls ==")
    outcome_id = desk.record_outcome(
        "AVGO", "WATCH call worked, +4% in two sessions.",
        trace_id=call.trace_id)
    emit(f"Outcome stored as mem:{outcome_id}, linked to trace "
         f"{call.trace_id}. The next AVGO review will cite it.")

    emit("\n== Benchmark: stuffing vs retrieval ==")
    for r in run_benchmark(memory):
        emit(f"{r.strategy:32} avg_tokens={r.avg_tokens:8.1f} "
             f"recall={r.recall:.3f} precision={r.precision:.3f}")

    return "\n".join(out)


if __name__ == "__main__":
    main()
