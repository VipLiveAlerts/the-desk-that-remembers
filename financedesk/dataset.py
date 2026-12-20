"""Benchmark v2 dataset: a realistic desk history with ground truth.

120 memories across 12 topics (10 each: findings, outcomes, mistakes,
rules) and 60 queries (5 per topic), each query labeled with the exact
memory ids a correct answer needs. Distractors are deliberate: same
ticker, different aspect; same aspect, different ticker — so precision is
earned, not free.

Fully deterministic: fixed seed, fixed ids, fixed timestamps. Anyone can
regenerate the identical dataset and reproduce the published numbers:

    python -m financedesk.benchmark --v2
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .memory import Memory

SEED = 20261213
BASE_TIME = 1_764_000_000.0          # fixed epoch; no wall-clock anywhere

# topic -> (ticker, aspects) ; each aspect becomes memories + queries
_TOPICS: dict[str, dict] = {
    "AVGO": {
        "findings": [
            "Broadcom surged 8.72% to $350.80, best day since November 2025, after raising fiscal 2027 AI chip revenue outlook to $125 billion.",
            "Broadcom custom AI accelerator orders from hyperscalers doubled; networking attach rate rising with each cluster deployment.",
            "Broadcom software segment (VMware) recurring revenue grew double digits, smoothing chip cyclicality.",
            "Analysts raised Broadcom price targets after the AI outlook raise; SOX index confirming the move at +4.24%.",
            "Broadcom gross margin held above 75% despite mix shift toward custom silicon.",
        ],
        "outcomes": [
            "AVGO outcome: bought the guidance-raise breakout, +6% in a week. Chasing strength worked when guidance was raised.",
            "AVGO outcome: trimmed into strength after +12% run, redeployed into MU; discipline rule paid.",
        ],
        "mistakes": [
            "AVGO mistake: sold the whole position before earnings fearing a guide-down; stock gapped up 9%. Recorded: do not pre-sell raised-guidance names.",
        ],
        "rules": [
            "Rule: never chase a stock up more than 15% in a day without raised guidance.",
            "Rule: max position 20% of book in any single semiconductor name.",
        ],
        "queries": [
            ("Why did Broadcom surge and what is the AI chip revenue outlook?", [0]),
            ("How did chasing AVGO strength work out for the desk?", [5]),
            ("What mistake did the desk make selling AVGO early?", [7]),
            ("What is the desk rule about chasing a stock up big in one day?", [8]),
            ("Broadcom software VMware recurring revenue growth?", [2]),
        ],
    },
    "NVDA": {
        "findings": [
            "Nvidia data-center revenue beat again; Blackwell ramp ahead of schedule, supply still the constraint.",
            "Nvidia gross margin compressed two points on Blackwell transition costs; management guided recovery next quarter.",
            "Hyperscaler capex guides imply Nvidia accelerator demand visibility into fiscal 2028.",
            "Nvidia networking (NVLink, InfiniBand) attach growing faster than compute alone.",
            "Export-control headlines hit Nvidia intraday; stock recovered by close as licenses clarified.",
        ],
        "outcomes": [
            "NVDA outcome: chased a +18% day with no guidance raise, -11% in three days. Mistake recorded.",
            "NVDA outcome: bought the export-control dip, +8% in two weeks. Headline dips with intact guidance are buyable.",
        ],
        "mistakes": [
            "NVDA mistake: chased momentum after a double-digit day twice in October; both entries underwater within a week.",
        ],
        "rules": [
            "Never chase NVDA after a double-digit day. Recorded mistake, October.",
            "Rule: no new positions into earnings week for NVDA; blackout applies.",
        ],
        "queries": [
            ("How did chasing NVDA after a huge day work out?", [5, 7]),
            ("What is the desk rule on chasing NVDA?", [8]),
            ("Nvidia Blackwell ramp and data-center revenue status?", [0]),
            ("Did buying the Nvidia export-control dip work?", [6]),
            ("Nvidia gross margin compression cause?", [1]),
        ],
    },
    "BTC": {
        "findings": [
            "Bitcoin bounced to $47,600 even as spot ETFs bled $197 million in a single day.",
            "Ledger Taproot warning: up to 1,211 BTC exposed across roughly 52,000 bc1p addresses; 22 addresses emptied Dec 1-10.",
            "Bitcoin ETF inflows turned positive again after three outflow days; basis trade unwinding slowed.",
            "Miner selling pressure eased post-halving as hashprice recovered with fees.",
            "Bitcoin dominance rising while altcoins lag; capital rotating to quality.",
        ],
        "outcomes": [
            "BTC outcome: warned holders about Ledger Taproot exposure early; alert engagement tripled, Kraken signups followed.",
            "BTC outcome: bought the ETF-outflow dip at $44k, +7% in ten days.",
        ],
        "mistakes": [
            "BTC mistake: ignored a wallet security warning in September and alerted late; reach suffered. Security warnings go out same day now.",
        ],
        "rules": [
            "Rule: security warning live means no adding to BTC exposure until the warning clears.",
            "Rule: position size halves after two consecutive losing calls.",
        ],
        "queries": [
            ("What is the Ledger Taproot Bitcoin security exposure?", [1]),
            ("Bitcoin price versus ETF flows right now?", [0, 2]),
            ("What mistake did the desk make with a wallet security warning?", [7]),
            ("Desk rule when a Bitcoin security warning is live?", [8]),
            ("How did buying the BTC ETF outflow dip perform?", [6]),
        ],
    },
    "OIL": {
        "findings": [
            "Brent crude crashed 6.0% to $84.77 and WTI fell 5.75% to $77.20, lowest closes since August.",
            "Middle East de-escalation hopes drained the war premium from crude; weekly Brent loss 7.49%.",
            "OPEC+ compliance slipped as two members pumped above quota; inventories built.",
            "US shale rig count flat; production growth slowing at sub-$80 WTI.",
            "Refining crack spreads narrowed as gasoline demand softened seasonally.",
        ],
        "outcomes": [
            "OIL outcome: shorted Brent into the de-escalation headline, +5% captured before covering.",
            "OIL outcome: bought energy shares on the crash too early, -4% before stabilizing.",
        ],
        "mistakes": [
            "OIL mistake: treated a war-premium spike as a trend in August and bought the top; premium mean-reverts fast.",
        ],
        "rules": [
            "Rule: never chase an oil spike driven by geopolitics without inventory confirmation.",
            "Rule: energy exposure capped at 10% of book given headline volatility.",
        ],
        "queries": [
            ("Why did Brent and WTI crude crash to August lows?", [0, 1]),
            ("OPEC compliance and inventory situation?", [2]),
            ("Desk mistake buying the oil war premium top?", [7]),
            ("How did shorting Brent on de-escalation work?", [5]),
            ("US shale rig count and production at current WTI?", [3]),
        ],
    },
    "META": {
        "findings": [
            "Meta gained 5.85% on AI capex optimism and reaccelerating ad revenue growth.",
            "Meta AI assistant monthly users crossed internal targets; monetization still early.",
            "Reality Labs losses narrowed slightly; Quest attach improving with price cuts.",
            "Meta ad pricing power returned as Advantage+ automation adoption widened among small advertisers.",
            "Meta open-source Llama releases driving developer mindshare and cloud partnerships.",
        ],
        "outcomes": [
            "META outcome: bought the capex-optimism breakout, +9% in three weeks.",
            "META outcome: held through Reality Labs loss headline; ad strength carried the stock.",
        ],
        "mistakes": [
            "META mistake: sold on capex-spending fear in the spring; stock ran 20% without us. Capex fear is not a sell signal when ads accelerate.",
        ],
        "rules": [
            "Rule: do not sell META on capex headlines while ad revenue growth accelerates.",
            "Rule: max position 15% in any single social media name.",
        ],
        "queries": [
            ("Why did Meta stock jump on AI capex and ads?", [0]),
            ("Desk mistake selling Meta on capex fear?", [7, 8]),
            ("Meta Reality Labs losses and Quest status?", [2]),
            ("Advantage+ ad automation adoption effect on pricing?", [3]),
            ("How did buying the Meta breakout perform?", [5]),
        ],
    },
    "MU": {
        "findings": [
            "Micron jumped 6.62% as the Philadelphia Semiconductor Index ripped 4.24% on AI memory demand.",
            "HBM memory sold out through next year; Micron pricing power strongest in a decade.",
            "Micron DRAM contract prices rose double digits quarter over quarter.",
            "NAND oversupply easing as producers cut wafer starts.",
            "Micron capex discipline holding despite HBM windfall; buyback resumed.",
        ],
        "outcomes": [
            "MU outcome: rotated AVGO trims into Micron before HBM headlines, +11% captured.",
            "MU outcome: added on SOX confirmation day, position green within a week.",
        ],
        "mistakes": [
            "MU mistake: underestimated HBM pricing power and sized too small in the spring.",
        ],
        "rules": [
            "Rule: memory names get sized on contract-price direction, not spot headlines.",
            "Rule: semiconductor basket total capped at 35% of book.",
        ],
        "queries": [
            ("Why did Micron jump with the semiconductor index?", [0]),
            ("HBM memory supply and Micron pricing power?", [1]),
            ("Desk mistake sizing Micron HBM exposure?", [7]),
            ("Micron DRAM contract price direction?", [2]),
            ("How did rotating into Micron perform?", [5]),
        ],
    },
    "RATES": {
        "findings": [
            "Fed held rates steady and signaled two hikes in 2027; duration-sensitive names lagged the tape.",
            "Ten-year Treasury yield backed up to cycle highs as term premium rebuilt.",
            "Inflation prints cooled for a third month; shelter component finally rolling over.",
            "Credit spreads stayed tight despite rate volatility; no stress in high yield.",
            "Dollar strengthened on rate differentials, pressuring multinationals' guidance.",
        ],
        "outcomes": [
            "RATES outcome: underweight duration into the Fed hold paid as yields rose.",
            "RATES outcome: gold position hedged the rate backup, portfolio drawdown halved.",
        ],
        "mistakes": [
            "RATES mistake: positioned for cuts that never came in the summer; fought the Fed and paid for it.",
        ],
        "rules": [
            "Rule: never position against the Fed's stated path without two confirming inflation prints.",
            "Rule: rate-sensitive exposure reviewed after every CPI print.",
        ],
        "queries": [
            ("What did the Fed signal on 2027 rates?", [0]),
            ("Desk mistake positioning for rate cuts?", [7, 8]),
            ("Inflation shelter component trend?", [2]),
            ("Ten-year Treasury yield and term premium?", [1]),
            ("Credit spreads high yield stress check?", [3]),
        ],
    },
    "GOLD": {
        "findings": [
            "Gold recaptured $3,800 an ounce as real yields eased and central-bank buying continued.",
            "Central banks bought gold for a fifteenth straight month; reserve diversification structural.",
            "Gold miners lagging bullion; operating leverage not yet priced.",
            "ETF gold holdings rebuilding after two years of outflows.",
            "Silver beta to gold rising as industrial demand met investment flows.",
        ],
        "outcomes": [
            "GOLD outcome: held bullion through the rate backup; hedge worked as designed.",
            "GOLD outcome: added miners on the lag; catch-up trade +7%.",
        ],
        "mistakes": [
            "GOLD mistake: traded gold like a risk asset in March and sold the hedge before the drawdown it was meant to cover.",
        ],
        "rules": [
            "Rule: gold hedge is structural, minimum 5% of book, not a trade.",
            "Rule: miners sized at half the bullion weight given equity beta.",
        ],
        "queries": [
            ("Why did gold recapture 3800 dollars?", [0]),
            ("Central bank gold buying streak?", [1]),
            ("Desk mistake selling the gold hedge early?", [7, 8]),
            ("Gold miners lagging bullion opportunity?", [2]),
            ("ETF gold holdings flows rebuilding?", [3]),
        ],
    },
    "ETH": {
        "findings": [
            "Ethereum followed Bitcoin higher; spot ETF flows positive for a third session.",
            "Ethereum staking yields compressed as validator queue lengthened.",
            "Layer-2 activity hit records; base-layer fee burn slowed with blob pricing.",
            "Ethereum upgrade testnet passed; mainnet window announced for next quarter.",
            "ETH/BTC ratio stabilized after months of underperformance.",
        ],
        "outcomes": [
            "ETH outcome: rotated a slice of BTC gains into ETH on ETF flow turn, +5%.",
            "ETH outcome: held staking position through volatility; yield cushioned drawdown.",
        ],
        "mistakes": [
            "ETH mistake: chased a layer-2 narrative token instead of ETH itself; narrative beta cut both ways.",
        ],
        "rules": [
            "Rule: crypto exposure stays in BTC and ETH majors; narrative tokens are watchlist only.",
            "Rule: staking lockups counted against liquidity budget.",
        ],
        "queries": [
            ("Ethereum ETF flows and price follow-through?", [0]),
            ("ETH staking yield compression cause?", [1]),
            ("Desk mistake chasing layer-2 narrative tokens?", [7, 8]),
            ("Ethereum upgrade testnet status?", [3]),
            ("Layer-2 activity and fee burn trend?", [2]),
        ],
    },
    "TSLA": {
        "findings": [
            "Tesla fell after quarterly deliveries missed whisper estimates despite price cuts.",
            "Tesla energy storage deployments hit a record; margin mix improving.",
            "Robotaxi pilot expanded to a second city with safety drivers aboard.",
            "Tesla auto gross margin ex-credits stabilized after four quarters of compression.",
            "Competition in China intensified; local rivals gaining share at lower price points.",
        ],
        "outcomes": [
            "TSLA outcome: stayed flat into deliveries per blackout discipline; avoided the -6% gap.",
            "TSLA outcome: small energy-segment thesis position green on storage records.",
        ],
        "mistakes": [
            "TSLA mistake: bought the robotaxi headline spike last year; faded 15% in a month. Headlines are not deliveries.",
        ],
        "rules": [
            "Rule: no new positions into earnings or delivery prints for TSLA.",
            "Rule: narrative-driven names capped at 5% position size.",
        ],
        "queries": [
            ("Why did Tesla fall on deliveries?", [0]),
            ("Tesla energy storage deployment record?", [1]),
            ("Desk mistake buying the robotaxi headline spike?", [7]),
            ("Tesla auto gross margin stabilization?", [3]),
            ("China EV competition share pressure on Tesla?", [4]),
        ],
    },
    "AAPL": {
        "findings": [
            "Apple edged higher ahead of services revenue update; iPhone demand steady in upgrade cycle.",
            "Services gross margin near record; installed base monetization compounding.",
            "Apple Intelligence features rolling out in phases; upgrade pull-forward debated.",
            "China iPhone share stabilized after promotional pricing.",
            "Buyback pace remains the largest in the market; float shrinking steadily.",
        ],
        "outcomes": [
            "AAPL outcome: core holding compounded quietly; dividend plus buyback yield beat cash.",
            "AAPL outcome: added on China-share scare dip; recovered within the quarter.",
        ],
        "mistakes": [
            "AAPL mistake: overweighted handset cycle timing and underweighted services compounding in sizing.",
        ],
        "rules": [
            "Rule: Apple sized as a services compounder, not a handset trade.",
            "Rule: mega-cap core positions reviewed quarterly, not on headlines.",
        ],
        "queries": [
            ("Apple services revenue and iPhone demand status?", [0, 1]),
            ("Apple Intelligence rollout upgrade effect?", [2]),
            ("Desk mistake sizing Apple on handset cycle?", [7, 8]),
            ("China iPhone share stabilization?", [3]),
            ("Apple buyback pace float shrink?", [4]),
        ],
    },
    "DESK": {
        "findings": [
            "Desk weekly review: alert accuracy improved after outcome write-backs began; vetoed calls would have lost money twice.",
            "Audience growth correlates with security-warning alerts; utility content outperforms price calls.",
            "Affiliate conversion best on education-first posts, worst on hype posts.",
            "Posting cadence spaced one channel at a time ended platform warnings; blasts caused suspensions.",
            "Reels reach non-followers; feed photos reach existing followers only.",
        ],
        "outcomes": [
            "DESK outcome: paced posting week finished with zero platform warnings and steady follower growth.",
            "DESK outcome: Ledger warning alert became the best-performing post of the quarter.",
        ],
        "mistakes": [
            "DESK mistake: identical blast posts across linked accounts triggered two suspensions. Never blast again.",
        ],
        "rules": [
            "Rule: never blast identical posts across linked accounts; pace one channel at a time.",
            "Rule: every image approved before posting, no exceptions.",
        ],
        "queries": [
            ("What caused the desk account suspensions?", [7, 8]),
            ("Which content converts affiliate signups best?", [2]),
            ("Reels versus feed photos reach difference?", [4]),
            ("Alert accuracy improvement from outcome write-backs?", [0]),
            ("Security warning alerts audience growth effect?", [1]),
        ],
    },
}


@dataclass
class BenchQuery:
    question: str
    needed_ids: list[str]        # ground-truth memory ids
    topic: str


def build_dataset() -> tuple[list[Memory], list[BenchQuery]]:
    """Deterministic 120-memory / 60-query dataset with ground truth."""
    rng = random.Random(SEED)
    memories: list[Memory] = []
    queries: list[BenchQuery] = []
    authors = {"finding": "research", "outcome": "desk",
               "mistake": "desk", "rule": "desk"}

    for topic, spec in _TOPICS.items():
        topic_ids: list[str] = []
        groups = [("finding", spec["findings"]), ("outcome", spec["outcomes"]),
                  ("mistake", spec["mistakes"]), ("rule", spec["rules"])]
        index = 0
        for kind, texts in groups:
            for text in texts:
                mem_id = f"{topic.lower()}-{index:02d}"
                tags = [topic.lower(), kind]
                if kind == "mistake":
                    tags.append("mistake")
                memories.append(Memory(
                    text=text, author=authors[kind], kind=kind, tags=tags,
                    id=mem_id,
                    created_at=BASE_TIME + len(memories) * 3600.0))
                topic_ids.append(mem_id)
                index += 1
        for question, needed_idx in spec["queries"]:
            queries.append(BenchQuery(
                question=question,
                needed_ids=[topic_ids[i] for i in needed_idx],
                topic=topic))

    rng.shuffle(memories)        # insertion order must not leak relevance
    return memories, queries
