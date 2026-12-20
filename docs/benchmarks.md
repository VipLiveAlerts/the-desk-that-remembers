# Benchmark v2 — context-stuffing vs engineered retrieval

Dataset: **120 memories**, **60 ground-truth queries**, corpus ≈ 2,521 tokens.

## Live on Meko Cloud (measured 2026-12-14)

Datapack seeded with the 120 dataset memories; identical harness, retrieval
served by Meko `memory_search` over MCP. Reproduce with
`python -m financedesk.meko_live --state <seed-state.json>` (seeds once,
then end-to-end desk run + benchmark, latency_reps=1).

| Strategy | k | Avg tokens/req | Recall | Precision | p95 latency |
|---|---|---|---|---|---|
| context-stuffing baseline | — | 2,531.5 | 1.000 | 0.010 | — |
| Meko retrieval | 3 | 121.2 | 0.900 | 0.339 | 1,754 ms |
| Meko retrieval | 5 | 209.6 | 0.917 | 0.210 | 1,594 ms |
| Meko retrieval | 8 | 363.2 | 0.925 | 0.133 | 1,492 ms |

**Headline: 91.7% fewer tokens per request at k=5 on real Meko**, with
91.7% of ground-truth-needed memories surfaced. End-to-end on the same
datapack, the risk agent vetoed chasing NVDA +16%, citing the stored desk
rule (`mem:nvda-08`), the 15% chase cap (`mem:avgo-08`), and the recorded
past mistake (`mem:nvda-07`) — citations resolve because memory metadata
(author/kind/tags/local_id) round-trips through Meko intact.

Honest caveats: latency is network + hosted search (~1.5 s p95), not
in-process; the datapack also held a handful of live desk writes (research
finding, decision trace) during measurement, as a production datapack
would. Meko returns fuller memory text than the mock, so tokens/request
run higher than the offline reference at equal k.

## Offline reference (in-process TF-IDF mock)

Seeded and deterministic; reproduce with `python -m financedesk.benchmark --v2`.

| Strategy | k | Avg tokens/req | Median | Recall | Precision | Avg latency | p95 latency | Est. $/1k queries |
|---|---|---|---|---|---|---|---|---|
| context-stuffing baseline | — | 2,531.5 | 2,531.0 | 1.000 | 0.010 | 0.00 ms | 0.00 ms | $7.5946 |
| engineered retrieval | 3 | 75.1 | 73.5 | 0.967 | 0.372 | 0.28 ms | 0.38 ms | $0.2253 |
| engineered retrieval | 5 | 113.3 | 114.0 | 0.983 | 0.246 | 0.27 ms | 0.40 ms | $0.3399 |
| engineered retrieval | 8 | 162.8 | 171.0 | 0.992 | 0.181 | 0.27 ms | 0.39 ms | $0.4884 |

95.5% fewer tokens per request at k=5 on the mock. The mock is the
reproducible reference; the Meko table above is the production number.

Method: Same token counter (chars/4 approximation) on both strategies.
Baseline recall is 1.0 by construction; its precision is needed/corpus.
Cost column assumes $0.003/1K input tokens, illustrative only.

Signals are information, not guarantees. Nothing here is financial advice.
