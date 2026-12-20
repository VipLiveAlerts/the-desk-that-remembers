"""Market data tests: live parsing, fixture fallback, honest sourcing."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from financedesk.errors import DataSourceError, ValidationError
from financedesk.marketdata import MarketData, load_fixtures


def failing_fetch(url, timeout):
    raise DataSourceError("network down")


class TestFixtures(unittest.TestCase):
    def test_fixtures_load_and_cover_desk_tickers(self):
        fixtures = load_fixtures()
        for ticker in ("BTC", "ETH", "AVGO", "NVDA", "MU", "META"):
            self.assertIn(ticker, fixtures)

    def test_offline_event_is_labeled_fixture(self):
        event = MarketData(allow_live=False).event("avgo")   # case-insensitive
        self.assertEqual(event.ticker, "AVGO")
        self.assertEqual(event.source, "fixture")
        self.assertIn("source: fixture", event.finding_text())

    def test_unknown_ticker_raises_with_known_list(self):
        with self.assertRaises(DataSourceError) as ctx:
            MarketData(allow_live=False).event("ZZZZ")
        self.assertIn("AVGO", str(ctx.exception))

    def test_empty_ticker_rejected(self):
        with self.assertRaises(ValidationError):
            MarketData(allow_live=False).event("  ")

    def test_bad_timeout_rejected(self):
        with self.assertRaises(ValidationError):
            MarketData(timeout=0)


class TestLiveParsing(unittest.TestCase):
    def test_coingecko_live(self):
        def fetch(url, timeout):
            self.assertIn("coingecko", url)
            return {"bitcoin": {"usd": 48123.0, "usd_24h_change": 2.5}}
        event = MarketData(fetch_json=fetch).event("BTC")
        self.assertEqual(event.source, "coingecko-live")
        self.assertEqual(event.price, 48123.0)
        self.assertEqual(event.change_pct_24h, 2.5)

    def test_yahoo_live_computes_change(self):
        def fetch(url, timeout):
            self.assertIn("yahoo", url)
            return {"chart": {"result": [{"meta": {
                "regularMarketPrice": 110.0, "chartPreviousClose": 100.0}}]}}
        event = MarketData(fetch_json=fetch).event("AVGO")
        self.assertEqual(event.source, "yahoo-live")
        self.assertAlmostEqual(event.change_pct_24h, 10.0)

    def test_live_failure_falls_back_to_fixture(self):
        event = MarketData(fetch_json=failing_fetch).event("BTC")
        self.assertEqual(event.source, "fixture")

    def test_malformed_live_payload_falls_back(self):
        event = MarketData(fetch_json=lambda u, t: {"nope": 1}).event("ETH")
        self.assertEqual(event.source, "fixture")
        event = MarketData(
            fetch_json=lambda u, t: {"chart": {"result": []}}).event("MU")
        self.assertEqual(event.source, "fixture")

    def test_missing_change_is_none_not_crash(self):
        event = MarketData(
            fetch_json=lambda u, t: {"bitcoin": {"usd": 1.0}}).event("BTC")
        self.assertIsNone(event.change_pct_24h)


if __name__ == "__main__":
    unittest.main()
