"""The three desk agents. All share one MemoryLayer (one Meko datapack).

Research writes findings. Risk reads findings + rules + past mistakes and
can veto — deterministically, via the rule engine, citing the exact
memories behind the verdict. Alert turns an approved call into a
plain-English message composed ONLY from retrieved context, with a
``[mem:<id>]`` citation on every factual claim, machine-checked before the
alert leaves the desk.

The LLM is pluggable: ``complete(prompt) -> str``. The default is a
deterministic extractive stub so the whole pipeline runs (and is testable)
with no API keys; swap in any model for the live demo. The model narrates;
memory and rules decide.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from . import rules as rule_engine
from .errors import ValidationError
from .marketdata import MarketData, MarketEvent
from .memory import DecisionTrace, Memory, MemoryLayer, Retrieved
from .tokens import approx_tokens

Complete = Callable[[str], str]

_CITATION = re.compile(r"\[mem:([A-Za-z0-9_-]+)\]")


def extractive_stub(prompt: str) -> str:
    """No-LLM fallback: echoes the most relevant context lines, cited."""
    lines = []
    for ln in prompt.splitlines():
        ln = ln.strip()
        if ln.startswith("- [mem:"):
            lines.append(ln[2:])
    return " ".join(lines[:3]) if lines else "No relevant context found."


def _context_block(retrieved: list[Retrieved]) -> str:
    return "\n".join(
        f"- [mem:{r.memory.id}] ({r.memory.author}/{r.memory.kind} "
        f"rel={r.relevance}) {r.memory.text}"
        for r in retrieved)


def _snapshot(retrieved: list[Retrieved]) -> list[dict]:
    return [{"id": r.memory.id, "text": r.memory.text,
             "author": r.memory.author, "kind": r.memory.kind,
             "relevance": r.relevance} for r in retrieved]


def check_citations(text: str, retrieved: list[Retrieved]) -> list[str]:
    """Citation audit: every [mem:id] in the text must resolve to a memory
    that was actually retrieved for this call. Returns the list of
    unresolved citation ids (empty = clean). This is the machine check
    behind 'composed only from retrieved context'."""
    allowed = {r.memory.id for r in retrieved}
    return [cid for cid in _CITATION.findall(text) if cid not in allowed]


@dataclass
class DeskCall:
    ticker: str
    verdict: str            # BUY | WATCH | PASS | VETO
    alert_text: str
    trace_id: str
    size_factor: float = 1.0
    citations: list[str] = field(default_factory=list)


class ResearchAgent:
    name = "research"

    def __init__(self, memory: MemoryLayer,
                 market: MarketData | None = None):
        self.memory = memory
        self.market = market

    def ingest(self, ticker: str, finding: str,
               tags: list[str] | None = None) -> str:
        ticker = ticker.strip().upper()
        if not ticker:
            raise ValidationError("ticker must be non-empty")
        if not finding or not finding.strip():
            raise ValidationError("finding must be non-empty")
        return self.memory.add(Memory(
            text=f"{ticker}: {finding.strip()}", author=self.name,
            kind="finding", tags=[ticker.lower(), *(tags or [])]))

    def ingest_event(self, event: MarketEvent,
                     tags: list[str] | None = None) -> str:
        """Write a structured market event into shared memory, source and
        all, so downstream agents inherit provenance with the fact."""
        extra = [event.source]
        if event.change_pct_24h is not None and abs(event.change_pct_24h) >= 5:
            extra.append("big-move")
        return self.ingest(event.ticker, event.finding_text(),
                           tags=[*(tags or []), *extra])

    def ingest_market(self, tickers: list[str]) -> list[str]:
        """Pull live (or fixture) events for tickers into shared memory."""
        if self.market is None:
            raise ValidationError(
                "research agent has no MarketData source configured")
        return [self.ingest_event(e) for e in self.market.events(tickers)]


class RiskAgent:
    name = "risk"

    def __init__(self, memory: MemoryLayer,
                 complete: Complete = extractive_stub):
        self.memory = memory
        self.complete = complete

    def review(self, ticker: str, proposal: str
               ) -> tuple[rule_engine.RiskVerdict, DecisionTrace]:
        """Deterministic verdict from shared rules + recorded mistakes.

        Retrieval is kind-aware: rules, mistakes, and outcomes are pulled
        separately so a flood of findings can never crowd the desk's own
        rules out of the context window — the failure mode of naive
        top-k retrieval this project exists to fix.
        """
        started = time.perf_counter()
        ticker = ticker.strip().upper()
        rules = self.memory.search_kind(
            f"{ticker} rule never chase position earnings security", "rule",
            limit=8)
        mistakes = self.memory.search_kind(
            f"{ticker} mistake loss chased", "mistake", limit=5)
        outcomes = self.memory.search_kind(
            f"{ticker} outcome worked lost", "outcome", limit=8)
        findings = self.memory.search(
            f"{ticker} finding security warning", limit=5)

        verdict = rule_engine.evaluate(
            ticker, proposal, rules, mistakes, outcomes, findings)

        retrieved = rules + mistakes + outcomes
        prompt = (f"Proposal: {proposal}\nDesk rules and history:\n"
                  f"{_context_block(retrieved)}\n"
                  f"Verdict: {'APPROVED' if verdict.approved else 'VETO'} "
                  f"(size factor {verdict.size_factor}).\n"
                  "Explain the verdict in one sentence, citing memories.")
        narration = self.complete(prompt)
        reasoning = verdict.explanation + f"\nNarration: {narration}"

        trace = DecisionTrace(
            question=f"Risk review: {proposal}", agent=self.name,
            retrieved_ids=[r.memory.id for r in retrieved],
            relevance_scores=[r.relevance for r in retrieved],
            reasoning=reasoning,
            answer=("APPROVED" if verdict.approved else "VETO")
                   + f" size_factor={verdict.size_factor}",
            tokens_sent=approx_tokens(prompt),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            context_snapshot=_snapshot(retrieved))
        self.memory.record_trace(trace)
        return verdict, trace


class AlertAgent:
    name = "alert"

    def __init__(self, memory: MemoryLayer,
                 complete: Complete = extractive_stub):
        self.memory = memory
        self.complete = complete

    def compose(self, ticker: str, verdict: str,
                size_factor: float = 1.0) -> tuple[str, DecisionTrace]:
        started = time.perf_counter()
        ticker = ticker.strip().upper()
        retrieved = self.memory.search(f"{ticker} finding outlook outcome",
                                       limit=8)
        # An alert for a ticker cites ticker-relevant context. Generic
        # word overlap ("outcome", "finding") must not drag another
        # name's history into this call's trace.
        relevant = [r for r in retrieved
                    if ticker.lower() in r.memory.text.lower()
                    or ticker.lower() in [t.lower() for t in r.memory.tags]]
        retrieved = (relevant or retrieved)[:5]
        prompt = (f"Write a plain-English {verdict} alert for {ticker} using "
                  f"only the context below. Cite every fact as [mem:<id>].\n"
                  f"{_context_block(retrieved)}")
        body = self.complete(prompt)
        unresolved = check_citations(body, retrieved)
        if unresolved:
            # Never ship an alert citing memory that was not retrieved.
            # Fall back to the extractive composition, which cannot invent
            # citations, and say so in the trace.
            body = extractive_stub(prompt)
            note = (f"Model output cited unretrieved memories "
                    f"{unresolved}; fell back to extractive composition.")
        else:
            note = "Alert composed solely from retrieved shared memory; " \
                   "all citations resolve."
        size_note = ("" if size_factor == 1.0
                     else f"\nPosition size factor: {size_factor} "
                          f"(desk risk rule).")
        text = f"{ticker} — {verdict}\n\n{body}{size_note}"
        trace = DecisionTrace(
            question=f"Compose {verdict} alert for {ticker}", agent=self.name,
            retrieved_ids=[r.memory.id for r in retrieved],
            relevance_scores=[r.relevance for r in retrieved],
            reasoning=note, answer=text,
            tokens_sent=approx_tokens(prompt),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            context_snapshot=_snapshot(retrieved))
        self.memory.record_trace(trace)
        return text, trace


class FinanceDesk:
    """Orchestrates research -> risk -> alert over one shared memory."""

    def __init__(self, memory: MemoryLayer,
                 complete: Complete = extractive_stub,
                 market: MarketData | None = None):
        self.memory = memory
        self.research = ResearchAgent(memory, market)
        self.risk = RiskAgent(memory, complete)
        self.alert = AlertAgent(memory, complete)

    def add_rule(self, rule: str, tags: list[str] | None = None) -> str:
        if not rule or not rule.strip():
            raise ValidationError("rule must be non-empty")
        return self.memory.add(Memory(
            text=rule.strip(), author="desk", kind="rule",
            tags=["rule", *(tags or [])]))

    def record_mistake(self, ticker: str, mistake: str) -> str:
        return self.memory.add(Memory(
            text=f"{ticker.upper()} mistake: {mistake.strip()}",
            author="desk", kind="mistake",
            tags=[ticker.lower(), "mistake"]))

    def record_outcome(self, ticker: str, outcome: str,
                       trace_id: str | None = None) -> str:
        """Learning loop: outcomes become memories future calls must reckon
        with, linked back to the trace that produced the call."""
        outcome_id = self.memory.add(Memory(
            text=f"{ticker.upper()} outcome: {outcome.strip()}",
            author="desk", kind="outcome",
            tags=[ticker.lower(), "outcome"]))
        if trace_id:
            for trace in self.memory.traces():
                if trace.id == trace_id:
                    trace.outcome_id = outcome_id
                    break
        return outcome_id

    def make_call(self, ticker: str, proposal: str,
                  verdict: str = "WATCH") -> DeskCall:
        ticker = ticker.strip().upper()
        risk_verdict, risk_trace = self.risk.review(ticker, proposal)
        if not risk_verdict.approved:
            text = (f"{ticker} — VETO\n\nRisk blocked this call.\n"
                    f"{risk_verdict.explanation}\n"
                    f"Full trace: {risk_trace.id}")
            return DeskCall(ticker, "VETO", text, risk_trace.id,
                            size_factor=0.0,
                            citations=[h.rule_id for h in risk_verdict.hits])
        text, alert_trace = self.alert.compose(
            ticker, verdict, size_factor=risk_verdict.size_factor)
        return DeskCall(ticker, verdict, text, alert_trace.id,
                        size_factor=risk_verdict.size_factor,
                        citations=_CITATION.findall(text))

    def explain(self, trace_id: str) -> str:
        """Answer 'why did the desk do that?' from the stored trace alone —
        including the exact context snapshot, so it works on search-first
        backends where the datapack cannot be dumped."""
        for trace in self.memory.traces():
            if trace.id == trace_id:
                lines = [f"Trace {trace.id} by {trace.agent}",
                         f"Question: {trace.question}",
                         f"Answer: {trace.answer}",
                         f"Reasoning: {trace.reasoning}",
                         f"Model: {trace.model} · Tokens sent: "
                         f"{trace.tokens_sent} · Latency: "
                         f"{trace.latency_ms} ms"]
                if trace.outcome_id:
                    lines.append(f"Outcome written back as mem:"
                                 f"{trace.outcome_id}")
                lines.append("Context used:")
                if trace.context_snapshot:
                    lines += [
                        f"  - [mem:{c['id']}] rel={c['relevance']} "
                        f"({c['author']}/{c['kind']}) {c['text']}"
                        for c in trace.context_snapshot]
                else:
                    lines.append("  (no context retrieved)")
                return "\n".join(lines)
        return f"No trace {trace_id} found."
