"""Market data for the research agent: live fetch, fixture fallback.

Free sources, no API keys:
- CoinGecko public API for crypto prices.
- Yahoo Finance chart API for equities/commodities.

Every fetch has a timeout and a graceful fallback to bundled fixtures
(``fixtures/market_fixtures.json``). The returned event always carries its
``source`` ("coingecko-live", "yahoo-live", or "fixture") so a finding
written into shared memory never pretends to be fresher than it is — the
desk's memory must be trustworthy or the traces built on it are worthless.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .errors import DataSourceError, ValidationError

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "market_fixtures.json"

# ticker -> (source, source_id)
CRYPTO_IDS = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana"}
EQUITY_SYMBOLS = {"AVGO", "NVDA", "MU", "META", "AAPL", "MSFT", "AMZN",
                  "TSLA", "AMD", "SPY", "QQQ", "CL=F", "GC=F"}

# Transport seam: (url, timeout) -> parsed JSON dict. Tests inject fakes.
FetchJson = Callable[[str, float], dict]


@dataclass
class MarketEvent:
    ticker: str
    price: float
    change_pct_24h: float | None
    headline: str
    source: str                       # coingecko-live | yahoo-live | fixture
    fetched_at: float = field(default_factory=time.time)

    def finding_text(self) -> str:
        change = (f", {self.change_pct_24h:+.2f}% in 24h"
                  if self.change_pct_24h is not None else "")
        return (f"{self.ticker} at ${self.price:,.2f}{change}. "
                f"{self.headline} (source: {self.source})")


def _fetch_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "financedesk/0.2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError,
            json.JSONDecodeError) as exc:
        raise DataSourceError(f"fetch failed for {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise DataSourceError(f"unexpected payload from {url}")
    return data


def load_fixtures(path: Path = FIXTURE_PATH) -> dict[str, dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataSourceError(f"cannot load fixtures {path}: {exc}") from exc
    events = data.get("events")
    if not isinstance(events, dict) or not events:
        raise DataSourceError("fixtures file has no events")
    return events


class MarketData:
    """Live-first market events with an honest fixture fallback."""

    def __init__(self, *, timeout: float = 8.0,
                 fetch_json: FetchJson | None = None,
                 fixtures: dict[str, dict] | None = None,
                 allow_live: bool = True) -> None:
        if timeout <= 0:
            raise ValidationError("timeout must be positive")
        self.timeout = timeout
        self._fetch = fetch_json or _fetch_json
        self._fixtures = fixtures if fixtures is not None else load_fixtures()
        self.allow_live = allow_live

    def tickers(self) -> list[str]:
        return sorted(self._fixtures)

    def _fixture_event(self, ticker: str) -> MarketEvent:
        raw = self._fixtures.get(ticker)
        if raw is None:
            raise DataSourceError(
                f"no live route and no fixture for {ticker!r}; "
                f"known tickers: {', '.join(self.tickers())}")
        return MarketEvent(
            ticker=ticker,
            price=float(raw["price"]),
            change_pct_24h=(float(raw["change_pct_24h"])
                            if raw.get("change_pct_24h") is not None else None),
            headline=str(raw.get("headline", "")),
            source="fixture")

    def _crypto_live(self, ticker: str) -> MarketEvent:
        coin = CRYPTO_IDS[ticker]
        url = ("https://api.coingecko.com/api/v3/simple/price"
               f"?ids={coin}&vs_currencies=usd&include_24hr_change=true")
        data = self._fetch(url, self.timeout)
        row = data.get(coin)
        if not isinstance(row, dict) or "usd" not in row:
            raise DataSourceError(f"CoinGecko returned no price for {ticker}")
        fixture = self._fixtures.get(ticker, {})
        return MarketEvent(
            ticker=ticker, price=float(row["usd"]),
            change_pct_24h=(float(row["usd_24h_change"])
                            if row.get("usd_24h_change") is not None else None),
            headline=str(fixture.get("headline", "")),
            source="coingecko-live")

    def _equity_live(self, ticker: str) -> MarketEvent:
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
               "?range=1d&interval=1d")
        data = self._fetch(url, self.timeout)
        try:
            meta = data["chart"]["result"][0]["meta"]
            price = float(meta["regularMarketPrice"])
            prev = float(meta.get("chartPreviousClose") or price)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise DataSourceError(
                f"Yahoo returned no usable quote for {ticker}") from exc
        change = ((price - prev) / prev * 100.0) if prev else None
        fixture = self._fixtures.get(ticker, {})
        return MarketEvent(
            ticker=ticker, price=price, change_pct_24h=change,
            headline=str(fixture.get("headline", "")),
            source="yahoo-live")

    def event(self, ticker: str) -> MarketEvent:
        """One market event. Live if reachable, fixture otherwise — the
        ``source`` field always says which. Unknown tickers raise."""
        ticker = ticker.strip().upper()
        if not ticker:
            raise ValidationError("ticker must be non-empty")
        if self.allow_live:
            try:
                if ticker in CRYPTO_IDS:
                    return self._crypto_live(ticker)
                if ticker in EQUITY_SYMBOLS:
                    return self._equity_live(ticker)
            except DataSourceError:
                pass                      # fall through to fixture
        return self._fixture_event(ticker)

    def events(self, tickers: list[str]) -> list[MarketEvent]:
        return [self.event(t) for t in tickers]
