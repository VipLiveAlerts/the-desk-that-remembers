"""Memory layer tests: validation, retrieval quality, determinism, edges."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from financedesk.errors import ValidationError
from financedesk.memory import (DecisionTrace, Memory, MockMemory, tokenize)


def mem(text, kind="finding", tags=None, author="research", mid=None,
        created=1000.0):
    kwargs = dict(text=text, author=author, kind=kind, tags=tags or [],
                  created_at=created)
    if mid:
        kwargs["id"] = mid
    return Memory(**kwargs)


class TestValidation(unittest.TestCase):
    def test_empty_text_rejected(self):
        with self.assertRaises(ValidationError):
            MockMemory().add(mem("   "))

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValidationError):
            MockMemory().add(mem("fact", kind="gossip"))

    def test_empty_author_rejected(self):
        with self.assertRaises(ValidationError):
            MockMemory().add(mem("fact", author=""))

    def test_oversized_text_rejected(self):
        with self.assertRaises(ValidationError):
            MockMemory().add(mem("x" * 20_001))

    def test_non_string_tags_rejected(self):
        with self.assertRaises(ValidationError):
            MockMemory().add(mem("fact", tags=[42]))

    def test_duplicate_id_rejected(self):
        store = MockMemory()
        store.add(mem("first", mid="dup"))
        with self.assertRaises(ValidationError):
            store.add(mem("second", mid="dup"))
        self.assertEqual(store.get("dup").text, "first")

    def test_duplicate_trace_id_rejected(self):
        store = MockMemory()
        trace = DecisionTrace(question="q", agent="a", retrieved_ids=[],
                              relevance_scores=[], reasoning="r", answer="x",
                              id="t1")
        store.record_trace(trace)
        with self.assertRaises(ValidationError):
            store.record_trace(trace)

    def test_bad_search_inputs(self):
        store = MockMemory()
        store.add(mem("bitcoin security warning"))
        for query, limit in [("", 5), ("   ", 5), ("bitcoin", 0),
                             ("bitcoin", -1)]:
            with self.assertRaises(ValidationError):
                store.search(query, limit=limit)

    def test_search_kind_validates_kind(self):
        with self.assertRaises(ValidationError):
            MockMemory().search_kind("x", "gossip")


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.store = MockMemory()
        self.store.add(mem("AVGO Broadcom AI chip outlook raised to $125B",
                           tags=["avgo"], mid="a1", created=1))
        self.store.add(mem("NVDA chased momentum, lost 11% in three days",
                           kind="mistake", tags=["nvda", "mistake"],
                           mid="n1", created=2))
        self.store.add(mem("Rule: never chase a stock up more than 15%",
                           kind="rule", tags=["rule"], mid="r1", created=3))
        self.store.add(mem("Brent crude crashed to $84.77, lowest since August",
                           tags=["oil"], mid="o1", created=4))

    def test_relevant_memory_ranks_first(self):
        hits = self.store.search("Broadcom AI chip outlook")
        self.assertEqual(hits[0].memory.id, "a1")
        self.assertGreater(hits[0].relevance, 0)
        self.assertLessEqual(hits[0].relevance, 1.0)

    def test_limit_respected(self):
        self.assertLessEqual(len(self.store.search("stock", limit=2)), 2)

    def test_no_overlap_returns_empty(self):
        self.assertEqual(self.store.search("quantum zucchini harvest"), [])

    def test_empty_store_returns_empty(self):
        self.assertEqual(MockMemory().search("anything"), [])

    def test_stopword_only_query_returns_empty(self):
        self.assertEqual(self.store.search("what is the"), [])

    def test_search_kind_filters(self):
        hits = self.store.search_kind("chase stock rule", "rule")
        self.assertTrue(hits)
        self.assertTrue(all(h.memory.kind == "rule" for h in hits))

    def test_deterministic_ranking(self):
        first = [(h.memory.id, h.relevance)
                 for h in self.store.search("chase stock outlook")]
        for _ in range(5):
            again = [(h.memory.id, h.relevance)
                     for h in self.store.search("chase stock outlook")]
            self.assertEqual(first, again)

    def test_index_invalidates_on_add(self):
        self.assertEqual(self.store.search("solana congestion"), [])
        self.store.add(mem("SOL Solana congestion eased after update",
                           tags=["sol"], mid="s1", created=5))
        hits = self.store.search("solana congestion")
        self.assertEqual(hits[0].memory.id, "s1")

    def test_tag_weighting(self):
        store = MockMemory()
        store.add(mem("market wrap mentions many names including avgo once",
                      mid="mention", created=1))
        store.add(mem("semiconductor demand update", tags=["avgo"],
                      mid="tagged", created=2))
        hits = store.search("avgo")
        self.assertEqual(hits[0].memory.id, "tagged")

    def test_stemming_and_number_normalization(self):
        self.assertIn("chas", tokenize("chasing"))
        self.assertIn("3800", tokenize("gold at $3,800"))
        store = MockMemory()
        store.add(mem("Gold recaptured $3,800 an ounce", mid="g1"))
        self.assertEqual(store.search("gold 3800")[0].memory.id, "g1")

    def test_unicode_and_emoji_text(self):
        store = MockMemory()
        store.add(mem("BTC 🚀 café momentum — naïve breakout", mid="u1"))
        hits = store.search("btc momentum breakout")
        self.assertEqual(hits[0].memory.id, "u1")

    def test_get_missing_returns_none(self):
        self.assertIsNone(self.store.get("nope"))


class TestTraceRoundTrip(unittest.TestCase):
    def test_to_dict_from_dict(self):
        trace = DecisionTrace(
            question="q", agent="risk", retrieved_ids=["a", "b"],
            relevance_scores=[0.9, 0.5], reasoning="r", answer="VETO",
            tokens_sent=123, latency_ms=1.5,
            context_snapshot=[{"id": "a", "text": "t", "author": "research",
                               "kind": "finding", "relevance": 0.9}],
            outcome_id="o1")
        clone = DecisionTrace.from_dict(trace.to_dict())
        self.assertEqual(clone, trace)

    def test_from_dict_ignores_unknown_fields(self):
        trace = DecisionTrace.from_dict({
            "question": "q", "agent": "a", "retrieved_ids": [],
            "relevance_scores": [], "reasoning": "r", "answer": "x",
            "future_field": "ignored"})
        self.assertEqual(trace.answer, "x")


if __name__ == "__main__":
    unittest.main()
