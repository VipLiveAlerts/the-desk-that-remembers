"""Live Meko verification: tools, seed-once, end-to-end desk, benchmark.

Run with MEKO_API_KEY + MEKO_DATAPACK_ID in the environment:

    python -m financedesk.meko_live --state /path/to/seed-state.json

Free-tier budget discipline: the 120-memory dataset is seeded exactly
once (state file records it; reruns skip seeding), and the benchmark
runs with latency_reps=1 (60 queries x 3 k-values = 180 searches).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .agents import FinanceDesk
from .benchmark import run_v2
from .dataset import build_dataset
from .memory import MekoMemory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="meko-seed-state.json",
                        help="seed-once marker file (keep outside the repo)")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args(argv)

    memory = MekoMemory()  # env: MEKO_API_KEY, MEKO_DATAPACK_ID

    tools = memory.list_tools()
    print(f"MCP tools ({len(tools)}): {', '.join(sorted(tools))}")

    memories, queries = build_dataset()
    state = {}
    if os.path.exists(args.state):
        with open(args.state, encoding="utf-8") as fh:
            state = json.load(fh)
    if state.get("datapack_id") == memory.datapack_id and state.get("seeded"):
        print(f"Seed: already seeded {state['seeded']} memories, skipping")
    else:
        for m in memories:
            memory.add(m)
        state = {"datapack_id": memory.datapack_id, "seeded": len(memories)}
        with open(args.state, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
        print(f"Seed: added {len(memories)} memories")

    # End-to-end: research write -> risk veto -> alert -> trace replay.
    desk = FinanceDesk(memory)
    desk.research.ingest(
        "NVDA", "NVDA up 16% today on no guidance raise; momentum chase "
                "setup forming into the close.", tags=["nvda", "momentum"])
    call = desk.make_call("NVDA", "Chase NVDA up 16% today, full size")
    print(f"E2E verdict: {call.verdict}")
    print(f"E2E alert: {call.alert_text[:300]}")
    print("E2E trace replay:")
    print(desk.explain(call.trace_id)[:800])

    if not args.skip_benchmark:
        report = run_v2(memory=memory, queries=queries, latency_reps=1)
        for row in report.rows:
            print(f"BENCH {row.strategy} k={row.k} tokens={row.avg_tokens} "
                  f"recall={row.recall} precision={row.precision} "
                  f"p95_ms={row.p95_latency_ms}")
        print(f"BENCH token reduction at k=5: "
              f"{report.token_reduction_pct_at_k5}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
