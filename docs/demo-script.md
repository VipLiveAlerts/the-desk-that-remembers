# Demo script — "The Desk That Remembers" (under 3:00, ContextCon submission)

Submissions close **Dec 20, 2026, 11:59 PM EST**; submit by **Dec 19**.
Every beat maps to a judging criterion. On-screen action is the real demo
(`python -m financedesk.demo`), never a mockup. Final take runs against the
live Meko datapack `the-desk-that-remembers`; `--deterministic --offline`
is the rehearsal/fallback mode with identical output.

## Shot list + voiceover (target runtime 2:55)

| Time | On screen (exact shot) | Voiceover (exact line) | Criterion |
|---|---|---|---|
| 0:00–0:15 | Title card: project name, "ContextCon — Theme 5: The Planner That Remembers." Token graphic fades in: **2,531 tokens/request**. | "Every AI trading tool forgets. Close the session, lose the desk. So agents re-research what another agent already learned — or stuff the whole history into every prompt, and pay for it on every request." | Impact 25% |
| 0:15–0:30 | Architecture diagram: Research / Risk / Alert agents around one Meko datapack; arrows labeled write / read / trace. | "The Desk That Remembers: three agents, one Meko datapack. Research writes findings. Risk reads the desk's rules and its past mistakes — and can veto. Alert composes from retrieved context only. Every call leaves a decision trace." | Meko 30%, Innovation 15% |
| 0:30–0:55 | Terminal, demo §1 live ingest. Zoom/highlight `via yahoo-live` source label and each `mem:<id>` as findings land in shared memory. | "Live ingest. Fresh market events land in shared memory with provenance on every memory. Written once — every agent benefits. No re-research, no copy-paste between prompts." | Meko 30%, Technical 20% |
| 0:55–1:25 | Demo §2: the AVGO WATCH call. Zoom on `[mem:<id>]` citations; highlight the citation-audit line. | "A call with receipts. Every fact in this alert cites the memory behind it — and a citation audit machine-checks that each one was actually retrieved for this call. If a model invents a citation, it's replaced by extractive composition. Automatically. The desk cannot hallucinate its receipts." | Meko 30%, Innovation 15% |
| 1:25–2:00 | Demo §3: type the proposal "Chase NVDA up 16%." Hold on the `[VETO]` lines: hard-block rule, 15% chase cap, two recorded past mistakes, each cited by memory id. **This is the proof moment — do not rush it.** | "Now the moment that matters. Chase NVDA up sixteen percent. Vetoed — deterministically. The hard-block rule, the chase cap, and two mistakes this desk already paid for, all retrieved from shared memory and cited. No LLM decided this. Same memory, same proposal, same verdict — every time." | Meko 30%, Impact 25% |
| 2:00–2:25 | Demo §4: trace replay. Scroll slowly: question, retrieved memories with relevance scores, reasoning, tokens sent, latency, context snapshot. | "Why did the desk do that? Answered from the decision trace alone: what was retrieved, the relevance scores, the reasoning, the tokens, the latency — the exact context, snapshotted. Auditability isn't a report you write later. It's stored with the call." | Meko 30%, Technical 20% |
| 2:25–2:40 | Demo §5: outcome write-back, then next AVGO review citing the desk's own track record. | "And it learns. Outcomes are written back as memories linked to their trace, so the next review cites the desk's own track record. One agent's learning becomes every agent's advantage." | Meko 30%, Innovation 15% |
| 2:40–2:55 | `docs/benchmarks.md` live-Meko table, full screen. Highlight the k=5 row. | "Measured, not marketed — against the live Meko datapack. One hundred twenty memories, sixty ground-truth queries. Context-stuffing: two thousand five hundred thirty-one tokens per request. Meko retrieval: two hundred ten. Ninety-one point seven percent fewer tokens, zero point nine one seven recall. Reproducible — run it yourself." | Technical 20%, Impact 25% |
| 2:55–3:00 | End card: project name, repo URL, datapack name, disclaimer line. | "The Desk That Remembers. Context is infrastructure." | Presentation 10% |

**Benchmark honesty rule:** numbers spoken on screen must match
`docs/benchmarks.md` at recording time and name the backend that produced
them. If the live-Meko run produces different numbers, record those and say
"measured against the live Meko datapack." Never present mock-backend
numbers as Meko results.

## Recording plan ($0)

1. **Capture:** OBS Studio (free) screen capture at 1080p, or the OS
   recorder. Terminal font ≥ 18pt, dark theme, window maximized; pre-run
   the demo once so caches are warm and output timing is known.
2. **Voiceover:** record VO separately (phone voice memo or OBS mic track)
   reading the exact lines above, then lay it over the capture in a free
   editor (CapCut desktop / iMovie / DaVinci Resolve free). Separate VO
   means a flubbed line never costs a re-run of the demo.
3. **Title/end cards + diagram:** one static slide each (Keynote/PowerPoint/
   Canva free), brand black + purple `#6B5EFF` + white, exported as PNG and
   dropped into the timeline. No stock footage, no generated video.
4. **Zooms:** editor scale/crop keyframes on the citation lines, `[VETO]`
   lines, and benchmark row — the three proof moments.
5. **Export:** 1080p MP4, loudness normalized, captions burned or uploaded
   as SRT (auto-captions corrected by hand — "Meko" and ticker symbols
   will be mangled otherwise). Upload **public** (YouTube unlisted does
   not count if the form asks for public — set Public), title:
   "The Desk That Remembers — ContextCon Demo".
6. **People's choice ($1,000):** cut beats 1:25–2:00 (the veto) as a
   45-second vertical (1080×1920) for social sharing. It is the most
   legible moment for non-judges. Post only on VipLiveAlerts-Pro channels,
   paced, with approval — never blasted.
7. **Finalist live demo:** same script live; `--deterministic --offline`
   guarantees identical output if venue network fails.

## Pre-record checklist

- [x] Live Meko run verified end-to-end (veto cites stored rule + mistake) — 2026-12-14
- [x] Benchmark table in `docs/benchmarks.md` matches numbers spoken — live-Meko k=5 row, updated 2026-12-14
- [ ] Terminal shows no API key, no `.env`, no private paths
- [ ] Disclaimer on end card: "Signals are information, not guarantees.
      Nothing here is financial advice."
- [ ] Runtime ≤ 2:59 measured on the exported file, not the timeline
- [ ] Video public, link opens logged-out
