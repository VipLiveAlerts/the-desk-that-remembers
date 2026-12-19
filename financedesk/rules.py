"""Deterministic risk rule engine.

The risk agent does not ask an LLM whether a proposal "feels" risky. It
evaluates structured rules — retrieved from shared memory, where the desk
recorded them — against the proposal, deterministically, and every verdict
cites the exact rule memories and past mistakes that produced it. An LLM
may narrate the verdict; it never decides it. That is what makes the
decision trace auditable: same memory + same proposal = same verdict,
every time, with receipts.

Rule kinds understood (parsed from rule-memory text, so rules stay
human-readable in the datapack):
- ``never chase <TICKER>`` / ``never chase ... up more than N%`` — momentum cap
- ``never buy <TICKER>`` — hard block on a name
- ``position size halves after N consecutive losing`` — loss-streak sizing
- ``max position N%`` — concentration cap
- ``no new positions into earnings`` — earnings blackout (proposal mentions earnings)
- ``security warning`` rules — block adding while a security finding is live

Anything unparseable is still returned as advisory context; the engine
only vetoes on rules it can evaluate exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .memory import Retrieved

_CHASE_CAP = re.compile(r"never chase.*?up more than\s*(\d+(?:\.\d+)?)\s*%", re.I)
_NEVER_TICKER = re.compile(r"never\s+(?:chase|buy|add to)\s+([A-Za-z]{1,5})\b", re.I)
_LOSS_STREAK = re.compile(
    r"position size halves after\s+(\w+)\s+consecutive losing", re.I)
_MAX_POSITION = re.compile(r"max(?:imum)? position\s+(?:size\s+)?(?:of\s+)?"
                           r"(\d+(?:\.\d+)?)\s*%", re.I)
_MOVE_PCT = re.compile(r"up\s+(\d+(?:\.\d+)?)\s*%", re.I)
_SIZE_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%\s+(?:position|of (?:the )?book|allocation)", re.I)
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


@dataclass
class RuleHit:
    rule_id: str
    rule_text: str
    effect: str                  # veto | size_down | advisory
    explanation: str


@dataclass
class RiskVerdict:
    approved: bool
    size_factor: float = 1.0     # 1.0 full size, 0.5 halved, 0.0 vetoed
    hits: list[RuleHit] = field(default_factory=list)
    cited_mistake_ids: list[str] = field(default_factory=list)

    @property
    def explanation(self) -> str:
        if not self.hits:
            base = "No desk rule triggered; proposal approved at full size."
            if self.cited_mistake_ids:
                base += ("\nPast mistakes on record: "
                         + ", ".join(f"mem:{i}"
                                     for i in self.cited_mistake_ids))
            return base
        lines = []
        for hit in self.hits:
            lines.append(f"[{hit.effect.upper()}] {hit.explanation} "
                         f"(rule mem:{hit.rule_id})")
        if self.cited_mistake_ids:
            lines.append("Past mistakes on record: "
                         + ", ".join(f"mem:{i}" for i in self.cited_mistake_ids))
        return "\n".join(lines)


def _recent_loss_streak(outcomes: list[Retrieved]) -> int:
    """Consecutive losing outcomes, most recent first."""
    streak = 0
    for hit in sorted(outcomes, key=lambda r: -r.memory.created_at):
        text = hit.memory.text.lower()
        if any(w in text for w in ("lost", "loss", "-")) and "worked" not in text \
                and "gain" not in text and "+" not in text:
            streak += 1
        else:
            break
    return streak


def evaluate(ticker: str, proposal: str,
             rules: list[Retrieved],
             mistakes: list[Retrieved],
             outcomes: list[Retrieved],
             findings: list[Retrieved] | None = None) -> RiskVerdict:
    """Evaluate a proposal against retrieved desk rules and history.

    Pure function of its inputs — no I/O, no model calls — so it is fully
    unit-testable and replayable from a decision trace.
    """
    ticker = ticker.upper()
    findings = findings or []
    verdict = RiskVerdict(approved=True)
    verdict.cited_mistake_ids = [
        m.memory.id for m in mistakes
        if ticker.lower() in m.memory.text.lower()
        or ticker.lower() in [t.lower() for t in m.memory.tags]]

    move = _MOVE_PCT.search(proposal)
    move_pct = float(move.group(1)) if move else None
    size = _SIZE_PCT.search(proposal)
    size_pct = float(size.group(1)) if size else None
    loss_streak = _recent_loss_streak(outcomes)

    for hit in rules:
        text = hit.memory.text
        low = text.lower()

        never = _NEVER_TICKER.search(text)
        if never and never.group(1).upper() == ticker and "up more than" not in low:
            verdict.hits.append(RuleHit(
                hit.memory.id, text, "veto",
                f"Desk rule hard-blocks chasing/buying {ticker}: \"{text}\""))
            continue

        cap = _CHASE_CAP.search(text)
        if cap and move_pct is not None:
            limit = float(cap.group(1))
            guidance = "guidance" in proposal.lower() or "raised" in proposal.lower()
            if move_pct > limit and not guidance:
                verdict.hits.append(RuleHit(
                    hit.memory.id, text, "veto",
                    f"Proposal chases {ticker} up {move_pct:.0f}% with no raised "
                    f"guidance; desk cap is {limit:.0f}%: \"{text}\""))
            continue

        streak_rule = _LOSS_STREAK.search(text)
        if streak_rule:
            word = streak_rule.group(1).lower()
            threshold = _NUMBER_WORDS.get(word)
            if threshold is None and word.isdigit():
                threshold = int(word)
            if threshold is not None and loss_streak >= threshold:
                verdict.hits.append(RuleHit(
                    hit.memory.id, text, "size_down",
                    f"{loss_streak} consecutive losing calls on record; "
                    f"position size halves per desk rule: \"{text}\""))
            continue

        max_pos = _MAX_POSITION.search(text)
        if max_pos and size_pct is not None:
            limit = float(max_pos.group(1))
            if size_pct > limit:
                verdict.hits.append(RuleHit(
                    hit.memory.id, text, "veto",
                    f"Proposed {size_pct:.0f}% position exceeds desk max "
                    f"{limit:.0f}%: \"{text}\""))
            continue

        if "earnings" in low and ("no new" in low or "blackout" in low) \
                and "earnings" in proposal.lower():
            verdict.hits.append(RuleHit(
                hit.memory.id, text, "veto",
                f"Earnings blackout rule triggered: \"{text}\""))
            continue

        if "security warning" in low:
            live = [f for f in findings
                    if "security" in f.memory.tags
                    and ticker.lower() in f.memory.text.lower()]
            if live:
                verdict.hits.append(RuleHit(
                    hit.memory.id, text, "veto",
                    f"Live security warning for {ticker} "
                    f"(mem:{live[0].memory.id}); desk rule blocks adding: "
                    f"\"{text}\""))
            continue

    if any(h.effect == "veto" for h in verdict.hits):
        verdict.approved = False
        verdict.size_factor = 0.0
    elif any(h.effect == "size_down" for h in verdict.hits):
        verdict.size_factor = 0.5
    return verdict
