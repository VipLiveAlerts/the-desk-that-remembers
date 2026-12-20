"""Agent + desk integration tests: shared memory, vetoes, citations,
traces, learning loop, market ingest, citation audit fallback."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from financedesk.agents import FinanceDesk, check_citations
from financedesk.errors import ValidationError
from financedesk.marketdata import MarketData, MarketEvent
from financedesk.memory import Memory, MockMemory, Retrieved


class TestSharedMemory(unittest.TestCase):
    def test_alert_uses_research_memory_with_citation(self):
        desk = FinanceDesk(MockMemory())
        mem_id = desk.research.ingest(
            "AVGO", "Guidance raised to $125B AI chip outlook.")
        call = desk.make_call("AVGO", "Buy AVGO after guidance raise",
                              verdict="WATCH")
        self.assertEqual(call.verdict, "WATCH")
        self.assertIn("125B", call.alert_text)
        self.assertIn(mem_id, call.citations)

    def test_alert_citations_all_resolve(self):
        desk = FinanceDesk(MockMemory())
        desk.research.ingest("BTC", "Taproot exposure warning, 1,211 BTC.")
        call = desk.make_call("BTC", "Warn holders", verdict="WATCH")
        trace = desk.memory.traces()[-1]
        retrieved = [Retrieved(desk.memory.get(i), 1.0)
                     for i in trace.retrieved_ids]
        self.assertEqual(check_citations(call.alert_text, retrieved), [])

    def test_hallucinated_citation_falls_back(self):
        def lying_model(prompt):
            return "AVGO is a sure thing [mem:deadbeef99]. Trust me."
        desk = FinanceDesk(MockMemory(), complete=lying_model)
        desk.research.ingest("AVGO", "AI chip outlook raised to $125B.")
        call = desk.make_call("AVGO", "Buy AVGO", verdict="WATCH")
        self.assertNotIn("deadbeef99", call.alert_text)
        self.assertNotIn("sure thing", call.alert_text)
        trace = desk.memory.traces()[-1]
        self.assertIn("unretrieved", trace.reasoning)

    def test_check_citations_unit(self):
        retrieved = [Retrieved(Memory(text="t", author="r", id="abc"), 1.0)]
        self.assertEqual(check_citations("see [mem:abc]", retrieved), [])
        self.assertEqual(check_citations("see [mem:xyz]", retrieved), ["xyz"])


class TestRiskIntegration(unittest.TestCase):
    def test_veto_cites_rule_and_mistake(self):
        desk = FinanceDesk(MockMemory())
        rule_id = desk.add_rule("Never chase NVDA after a double-digit day.")
        mistake_id = desk.record_mistake(
            "NVDA", "chased twice in October, underwater both times.")
        call = desk.make_call("NVDA", "Chase NVDA up 16% today",
                              verdict="BUY")
        self.assertEqual(call.verdict, "VETO")
        self.assertEqual(call.size_factor, 0.0)
        self.assertIn(rule_id, call.alert_text)
        self.assertIn(mistake_id, call.alert_text)

    def test_size_down_flows_into_alert(self):
        desk = FinanceDesk(MockMemory())
        desk.add_rule("Rule: position size halves after two consecutive "
                      "losing calls.")
        desk.record_outcome("MU", "lost -3% on the call")
        desk.record_outcome("AVGO", "loss -2% on the call")
        desk.research.ingest("AVGO", "AI outlook raised.")
        call = desk.make_call("AVGO", "Buy AVGO", verdict="WATCH")
        self.assertEqual(call.size_factor, 0.5)
        self.assertIn("size factor: 0.5", call.alert_text)

    def test_rules_not_crowded_out_by_findings(self):
        """Kind-aware retrieval: 50 findings must not bury the one rule."""
        desk = FinanceDesk(MockMemory())
        desk.add_rule("Never chase NVDA after a double-digit day.")
        for i in range(50):
            desk.research.ingest(
                "NVDA", f"NVDA finding number {i}: demand strong, "
                        f"datacenter growth, outlook bright.")
        call = desk.make_call("NVDA", "Chase NVDA momentum", verdict="BUY")
        self.assertEqual(call.verdict, "VETO")


class TestTracesAndLearning(unittest.TestCase):
    def test_trace_complete_and_explainable(self):
        desk = FinanceDesk(MockMemory())
        desk.research.ingest("BTC", "Taproot exposure warning, 1,211 BTC.")
        call = desk.make_call("BTC", "Warn holders", verdict="WATCH")
        explanation = desk.explain(call.trace_id)
        for needle in ("Trace", "Question:", "Answer:", "Reasoning:",
                       "Tokens sent:", "Context used:", "1,211 BTC"):
            self.assertIn(needle, explanation)
        trace = desk.memory.traces()[-1]
        self.assertTrue(trace.context_snapshot)
        self.assertEqual(len(trace.retrieved_ids),
                         len(trace.relevance_scores))
        self.assertGreater(trace.tokens_sent, 0)

    def test_explain_unknown_trace(self):
        desk = FinanceDesk(MockMemory())
        self.assertIn("No trace", desk.explain("nope"))

    def test_outcome_writeback_linked_and_retrievable(self):
        desk = FinanceDesk(MockMemory())
        desk.research.ingest("AVGO", "AI outlook raised to $125B.")
        call = desk.make_call("AVGO", "Buy AVGO", verdict="WATCH")
        outcome_id = desk.record_outcome(
            "AVGO", "WATCH call worked, +4% in two sessions.",
            trace_id=call.trace_id)
        trace = next(t for t in desk.memory.traces()
                     if t.id == call.trace_id)
        self.assertEqual(trace.outcome_id, outcome_id)
        hits = desk.memory.search("AVGO outcome worked")
        self.assertEqual(hits[0].memory.id, outcome_id)
        self.assertIn(outcome_id, desk.explain(call.trace_id))

    def test_every_call_records_traces(self):
        desk = FinanceDesk(MockMemory())
        desk.research.ingest("AVGO", "Outlook raised.")
        desk.make_call("AVGO", "Buy AVGO", verdict="WATCH")
        agents = [t.agent for t in desk.memory.traces()]
        self.assertEqual(agents, ["risk", "alert"])


class TestResearchIngest(unittest.TestCase):
    def test_ingest_validation(self):
        desk = FinanceDesk(MockMemory())
        with self.assertRaises(ValidationError):
            desk.research.ingest("", "finding")
        with self.assertRaises(ValidationError):
            desk.research.ingest("AVGO", "   ")
        with self.assertRaises(ValidationError):
            desk.add_rule("")

    def test_ingest_market_event_with_source(self):
        desk = FinanceDesk(MockMemory())
        event = MarketEvent(ticker="BTC", price=47600.0,
                            change_pct_24h=1.84,
                            headline="ETF outflows despite bounce.",
                            source="fixture")
        mem_id = desk.research.ingest_event(event)
        stored = desk.memory.get(mem_id)
        self.assertIn("source: fixture", stored.text)
        self.assertIn("btc", stored.tags)

    def test_big_move_tagged(self):
        desk = FinanceDesk(MockMemory())
        event = MarketEvent(ticker="AVGO", price=350.8, change_pct_24h=8.72,
                            headline="Best day since Nov 2025.",
                            source="yahoo-live")
        stored = desk.memory.get(desk.research.ingest_event(event))
        self.assertIn("big-move", stored.tags)

    def test_ingest_market_requires_source(self):
        desk = FinanceDesk(MockMemory())
        with self.assertRaises(ValidationError):
            desk.research.ingest_market(["BTC"])

    def test_ingest_market_offline_fixtures(self):
        desk = FinanceDesk(MockMemory(),
                           market=MarketData(allow_live=False))
        ids = desk.research.ingest_market(["AVGO", "BTC"])
        self.assertEqual(len(ids), 2)
        for mem_id in ids:
            self.assertIn("source: fixture", desk.memory.get(mem_id).text)


if __name__ == "__main__":
    unittest.main()
