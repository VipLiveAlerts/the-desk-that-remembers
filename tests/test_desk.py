"""Original phase-1 scenarios, kept as regression tests.

The deep suites live in test_memory / test_meko_client / test_rules /
test_agents / test_marketdata / test_benchmark. Run everything with:

    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from financedesk.agents import FinanceDesk
from financedesk.benchmark import run, seed_desk
from financedesk.memory import MockMemory


class TestPhaseOneScenarios(unittest.TestCase):
    def test_shared_memory_across_agents(self):
        desk = FinanceDesk(MockMemory())
        desk.research.ingest("AVGO", "Guidance raised to $125B AI chip outlook.")
        call = desk.make_call("AVGO", "Buy AVGO", verdict="WATCH")
        self.assertIn("125B", call.alert_text)

    def test_risk_veto_from_recorded_rule(self):
        desk = FinanceDesk(MockMemory())
        desk.add_rule("Never chase NVDA after a double-digit day.")
        call = desk.make_call("NVDA", "Chase NVDA", verdict="BUY")
        self.assertEqual(call.verdict, "VETO")

    def test_trace_explains_call(self):
        desk = FinanceDesk(MockMemory())
        desk.research.ingest("BTC", "Taproot exposure warning, 1,211 BTC at risk.")
        call = desk.make_call("BTC", "Warn holders", verdict="WATCH")
        explanation = desk.explain(call.trace_id)
        self.assertIn("Trace", explanation)
        self.assertIn("Tokens sent", explanation)

    def test_benchmark_retrieval_beats_stuffing_on_tokens(self):
        mem = MockMemory()
        seed_desk(mem)
        baseline, retrieval = run(mem)
        self.assertLess(retrieval.avg_tokens, baseline.avg_tokens)
        self.assertGreater(retrieval.recall, 0.5)

    def test_learning_loop_outcome_is_retrievable(self):
        desk = FinanceDesk(MockMemory())
        desk.record_outcome("AVGO", "WATCH call worked, +4%.")
        hits = desk.memory.search("AVGO outcome")
        self.assertTrue(hits)
        self.assertIn("worked", hits[0].memory.text)


if __name__ == "__main__":
    unittest.main()
