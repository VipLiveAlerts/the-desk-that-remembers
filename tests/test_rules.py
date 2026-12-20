"""Rule engine tests: every rule kind, veto explanations, purity."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from financedesk import rules
from financedesk.memory import Memory, Retrieved


def hit(text, kind="rule", mid="r1", tags=None, created=1000.0):
    return Retrieved(Memory(text=text, author="desk", kind=kind,
                            tags=tags or [], id=mid, created_at=created), 0.9)


class TestHardBlock(unittest.TestCase):
    def test_never_chase_ticker_vetoes(self):
        verdict = rules.evaluate(
            "NVDA", "Chase NVDA momentum",
            [hit("Never chase NVDA after a double-digit day.")], [], [])
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.size_factor, 0.0)
        self.assertIn("mem:r1", verdict.explanation)

    def test_other_ticker_not_blocked(self):
        verdict = rules.evaluate(
            "AVGO", "Buy AVGO",
            [hit("Never chase NVDA after a double-digit day.")], [], [])
        self.assertTrue(verdict.approved)

    def test_never_buy_lowercase(self):
        verdict = rules.evaluate(
            "TSLA", "Buy TSLA dip",
            [hit("rule: never buy TSLA into deliveries")], [], [])
        self.assertFalse(verdict.approved)


class TestChaseCap(unittest.TestCase):
    RULE = "Rule: never chase a stock up more than 15% in a day without raised guidance."

    def test_chase_above_cap_without_guidance_vetoes(self):
        verdict = rules.evaluate("NVDA", "Chase NVDA up 16% today",
                                 [hit(self.RULE)], [], [])
        self.assertFalse(verdict.approved)
        self.assertIn("16%", verdict.explanation)
        self.assertIn("15%", verdict.explanation)

    def test_chase_above_cap_with_guidance_allowed(self):
        verdict = rules.evaluate(
            "AVGO", "Buy AVGO up 16% after raised guidance",
            [hit(self.RULE)], [], [])
        self.assertTrue(verdict.approved)

    def test_move_below_cap_allowed(self):
        verdict = rules.evaluate("AVGO", "Buy AVGO up 8% today",
                                 [hit(self.RULE)], [], [])
        self.assertTrue(verdict.approved)

    def test_no_move_mentioned_no_veto(self):
        verdict = rules.evaluate("AVGO", "Buy AVGO for the long term",
                                 [hit(self.RULE)], [], [])
        self.assertTrue(verdict.approved)


class TestLossStreakSizing(unittest.TestCase):
    RULE = "Rule: position size halves after two consecutive losing calls."

    def outcomes(self, texts):
        return [hit(t, kind="outcome", mid=f"o{i}", created=1000.0 + i)
                for i, t in enumerate(texts)]

    def test_two_losses_halve_size(self):
        verdict = rules.evaluate(
            "AVGO", "Buy AVGO", [hit(self.RULE)], [],
            self.outcomes(["AVGO outcome: lost -3%", "MU outcome: loss -2%"]))
        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.size_factor, 0.5)

    def test_win_breaks_streak(self):
        verdict = rules.evaluate(
            "AVGO", "Buy AVGO", [hit(self.RULE)], [],
            self.outcomes(["AVGO outcome: lost -3%",
                           "MU outcome: worked, +5% gain"]))
        self.assertEqual(verdict.size_factor, 1.0)

    def test_one_loss_full_size(self):
        verdict = rules.evaluate(
            "AVGO", "Buy AVGO", [hit(self.RULE)], [],
            self.outcomes(["AVGO outcome: lost -3%"]))
        self.assertEqual(verdict.size_factor, 1.0)


class TestPositionCap(unittest.TestCase):
    def test_oversized_position_vetoes(self):
        verdict = rules.evaluate(
            "AVGO", "Take a 30% position in AVGO",
            [hit("Rule: max position 20% of book in any single name.")],
            [], [])
        self.assertFalse(verdict.approved)

    def test_within_cap_allowed(self):
        verdict = rules.evaluate(
            "AVGO", "Take a 10% position in AVGO",
            [hit("Rule: max position 20% of book in any single name.")],
            [], [])
        self.assertTrue(verdict.approved)


class TestEarningsBlackout(unittest.TestCase):
    def test_blackout_vetoes(self):
        verdict = rules.evaluate(
            "TSLA", "Buy TSLA into earnings tomorrow",
            [hit("Rule: no new positions into earnings for TSLA.")], [], [])
        self.assertFalse(verdict.approved)

    def test_no_earnings_mention_allowed(self):
        verdict = rules.evaluate(
            "TSLA", "Buy TSLA for energy segment",
            [hit("Rule: no new positions into earnings for TSLA.")], [], [])
        self.assertTrue(verdict.approved)


class TestSecurityWarning(unittest.TestCase):
    RULE = "Rule: security warning live means no adding to BTC exposure."

    def test_live_warning_vetoes(self):
        findings = [hit("BTC: Ledger Taproot security warning, 1,211 BTC "
                        "exposed", kind="finding", mid="f1",
                        tags=["btc", "security"])]
        verdict = rules.evaluate("BTC", "Add to BTC", [hit(self.RULE)],
                                 [], [], findings)
        self.assertFalse(verdict.approved)
        self.assertIn("mem:f1", verdict.explanation)

    def test_no_warning_allowed(self):
        verdict = rules.evaluate("BTC", "Add to BTC", [hit(self.RULE)],
                                 [], [], [])
        self.assertTrue(verdict.approved)


class TestMistakeCitationsAndPurity(unittest.TestCase):
    def test_mistakes_for_ticker_cited(self):
        mistakes = [hit("NVDA mistake: chased twice, underwater both times",
                        kind="mistake", mid="m1", tags=["nvda"]),
                    hit("OIL mistake: bought war premium top",
                        kind="mistake", mid="m2", tags=["oil"])]
        verdict = rules.evaluate("NVDA", "Buy NVDA", [], mistakes, [])
        self.assertEqual(verdict.cited_mistake_ids, ["m1"])
        self.assertIn("mem:m1", verdict.explanation)

    def test_no_rules_approves_full_size(self):
        verdict = rules.evaluate("AVGO", "Buy AVGO", [], [], [])
        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.size_factor, 1.0)
        self.assertIn("No desk rule triggered", verdict.explanation)

    def test_unparseable_rule_is_advisory_only(self):
        verdict = rules.evaluate(
            "AVGO", "Buy AVGO",
            [hit("Rule: trust the process and stay humble.")], [], [])
        self.assertTrue(verdict.approved)

    def test_deterministic_same_inputs_same_verdict(self):
        args = ("NVDA", "Chase NVDA up 16% today",
                [hit("Never chase NVDA after a double-digit day.")], [], [])
        self.assertEqual(rules.evaluate(*args).explanation,
                         rules.evaluate(*args).explanation)


if __name__ == "__main__":
    unittest.main()
