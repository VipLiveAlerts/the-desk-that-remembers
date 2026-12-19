# The Desk That Remembers

A multi-agent finance desk where every agent shares one memory — and every
call the desk makes can be explained from stored context in under two
minutes.

Built for **ContextCon: Remember Everything** (HackerEarth + Yugabyte),
Theme 5: Financial planning — "The Planner That Remembers." Submissions close **Dec 20, 2026, 11:59 PM EST**; demo video under 3 minutes.

## The problem

Trading desks run on context: what happened, what we decided, what it cost
us. Agent frameworks throw that away every session, or stuff the whole
history into every prompt until the facts get buried and the bill climbs.
Each agent relearns what another agent already knows. Nobody can answer
"why did the desk say that?" a week later.

## The build

Three agents, one [Meko](https://mekodata.ai) datapack as the shared
context layer:

- **Research agent** ingests market events (live CoinGecko/Yahoo, bundled
  fixtures as labeled fallback) and writes structured findings with
  provenance into shared memory.
- **Risk agent** reads the same memory — desk rules and recorded past
  mistakes, retrieved by kind so findings can never crowd them out — and
  vetoes deterministically via a rule engine. Every verdict cites the
  exact rule and mistake memories behind it. The model narrates; memory
  and rules decide.
- **Alert agent** composes plain-English alerts from retrieved context
  only, with a `[mem:<id>]` citation on every fact. A citation audit
  machine-checks that every citation resolves to a memory actually
  retrieved for that call; a model that invents one is replaced by
  extractive composition automatically.

Every decision stores a **trace**: what was retrieved, relevance scores,
the reasoning, tokens sent, latency, and a snapshot of the exact context
used. Outcomes are written back as memories linked to their trace, so
future calls cite the desk's own track record. One agent's learning
becomes every agent's advantage.

## Measured, not marketed

Benchmark v2 — 120 memories, 60 ground-truth-labeled queries, same token
counter on both sides. Full table and method:
[docs/benchmarks.md](docs/benchmarks.md).

**Live on Meko Cloud** (datapack seeded with the 120 dataset memories,
measured 2026-12-14 via `python -m financedesk.meko_live`):

| Strategy | k | Avg tokens/req | Recall | Precision | p95 latency |
|---|---|---|---|---|---|
| context-stuffing baseline | — | 2,531.5 | 1.000 | 0.010 | — |
| Meko retrieval | 3 | 121.2 | 0.900 | 0.339 | 1,754 ms |
| Meko retrieval | 5 | 209.6 | 0.917 | 0.210 | 1,594 ms |
| Meko retrieval | 8 | 363.2 | 0.925 | 0.133 | 1,492 ms |

**91.7% fewer tokens per request at k=5 on real Meko**, with 91.7% of the
needed memories surfaced. Baseline recall is 1.0 by construction —
everything is in the prompt, and the model pays full price to find the
needle, every request. The identical harness on the offline TF-IDF mock
(`python -m financedesk.benchmark --v2`) measures 95.5% fewer tokens at
k=5 with 0.983 recall; the mock is the reproducible reference, Meko is
the production number.

## Run it

No API keys needed (mock memory + extractive model stub, stdlib only):

```bash
python -m financedesk.demo                    # live data, fixture fallback
python -m financedesk.demo --deterministic --offline
python -m financedesk.benchmark --v2          # submission-grade numbers
python -m unittest discover -s tests          # 112 tests, all green
```

To run on Meko Cloud, create a free account at https://cloud.mekodata.ai,
make a datapack, generate an API key (Settings → API Keys), then:

```bash
export MEKO_API_KEY=...
export MEKO_DATAPACK_ID=...
python -m financedesk.demo
python -m financedesk.meko_live --state /tmp/meko-seed-state.json  # verify + seed-once + e2e + benchmark
```

The agents don't change — only the memory backend swaps. That's the point.

## Architecture

- `financedesk/memory.py` — one `MemoryLayer` interface; `MockMemory`
  (deterministic TF-IDF cosine, tag-weighted) for dev/tests/benchmark,
  `MekoMemory` (MCP `https://mcp.mekodata.ai/mcp` + REST) for production,
  hardened with timeouts, bounded retries with backoff + jitter on
  transient failures only, and strict response validation.
- `financedesk/agents.py` — research / risk / alert agents + desk
  orchestration, citation audit, trace replay, outcome write-back.
- `financedesk/rules.py` — deterministic risk rule engine: chase caps,
  hard blocks, loss-streak sizing, position caps, earnings blackouts,
  security-warning blocks. Pure function of retrieved memory + proposal.
- `financedesk/marketdata.py` — live CoinGecko/Yahoo events with honest
  fixture fallback; every event carries its source.
- `financedesk/dataset.py` + `financedesk/benchmark.py` — seeded
  120-memory / 60-query ground-truth dataset and the before/after harness.
- `financedesk/demo.py` — the exact flow the demo video walks through
  ([docs/demo-script.md](docs/demo-script.md)).
- `tests/` — 112 unit/integration/edge-case tests, stdlib `unittest`
  (also runs under pytest).

Signals are information, not guarantees. Nothing here is financial advice.
