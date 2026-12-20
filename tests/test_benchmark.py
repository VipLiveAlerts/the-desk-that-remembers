"""Benchmark + dataset + demo tests: reproducibility and honest numbers."""

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from financedesk.benchmark import report_markdown, run, run_v2, seed_desk
from financedesk.dataset import build_dataset
from financedesk.demo import main as demo_main
from financedesk.memory import MockMemory


class TestDataset(unittest.TestCase):
    def test_size_and_ground_truth(self):
        memories, queries = build_dataset()
        self.assertEqual(len(memories), 120)
        self.assertEqual(len(queries), 60)
        ids = {m.id for m in memories}
        self.assertEqual(len(ids), 120)                 # unique ids
        for q in queries:
            self.assertTrue(q.needed_ids)
            self.assertTrue(set(q.needed_ids) <= ids)   # truth exists

    def test_deterministic(self):
        m1, q1 = build_dataset()
        m2, q2 = build_dataset()
        self.assertEqual([m.id for m in m1], [m.id for m in m2])
        self.assertEqual([q.question for q in q1],
                         [q.question for q in q2])
        self.assertEqual([q.needed_ids for q in q1],
                         [q.needed_ids for q in q2])

    def test_kind_mix(self):
        memories, _ = build_dataset()
        kinds = {}
        for m in memories:
            kinds[m.kind] = kinds.get(m.kind, 0) + 1
        self.assertEqual(kinds, {"finding": 60, "outcome": 24,
                                 "mistake": 12, "rule": 24})


class TestBenchmarkV1(unittest.TestCase):
    def test_retrieval_beats_stuffing_on_tokens(self):
        mem = MockMemory()
        seed_desk(mem)
        baseline, retrieval = run(mem)
        self.assertLess(retrieval.avg_tokens, baseline.avg_tokens)
        self.assertGreater(retrieval.recall, 0.5)


class TestBenchmarkV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_v2(latency_reps=1)

    def test_shape(self):
        self.assertEqual(self.report.memories, 120)
        self.assertEqual(self.report.queries, 60)
        self.assertEqual([r.k for r in self.report.rows], [None, 3, 5, 8])

    def test_token_reduction_is_large_and_real(self):
        baseline = self.report.rows[0]
        k5 = next(r for r in self.report.rows if r.k == 5)
        self.assertLess(k5.avg_tokens, baseline.avg_tokens / 5)
        self.assertGreater(self.report.token_reduction_pct_at_k5, 80.0)

    def test_recall_and_precision_sane(self):
        for row in self.report.rows[1:]:
            self.assertGreater(row.recall, 0.8)
            self.assertLessEqual(row.recall, 1.0)
            self.assertGreater(row.precision, 0.1)
            self.assertLessEqual(row.precision, 1.0)
        # More k: recall non-decreasing, tokens increasing.
        recalls = [r.recall for r in self.report.rows[1:]]
        tokens = [r.avg_tokens for r in self.report.rows[1:]]
        self.assertEqual(recalls, sorted(recalls))
        self.assertEqual(tokens, sorted(tokens))

    def test_baseline_precision_is_needed_over_corpus(self):
        baseline = self.report.rows[0]
        self.assertEqual(baseline.recall, 1.0)
        self.assertLess(baseline.precision, 0.05)

    def test_reproducible_numbers(self):
        again = run_v2(latency_reps=1)
        for a, b in zip(self.report.rows, again.rows):
            self.assertEqual(a.avg_tokens, b.avg_tokens)
            self.assertEqual(a.recall, b.recall)
            self.assertEqual(a.precision, b.precision)

    def test_markdown_report(self):
        md = report_markdown(self.report)
        for needle in ("120 memories", "60", "context-stuffing baseline",
                       "engineered retrieval", "fewer tokens", "Method:"):
            self.assertIn(needle, md)


class TestDemoDeterminism(unittest.TestCase):
    def run_demo(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return demo_main(["--deterministic", "--offline"])

    def test_byte_identical_across_runs(self):
        first = self.run_demo()
        # Latency line is wall-clock; normalize it out, everything else
        # must be byte-identical.
        def scrub(text):
            return "\n".join(
                line.split("· Latency:")[0] if "Latency:" in line else line
                for line in text.splitlines())
        self.assertEqual(scrub(first), scrub(self.run_demo()))

    def test_demo_shows_the_whole_story(self):
        output = self.run_demo()
        for needle in ("Research ingests", "AVGO — WATCH", "NVDA — VETO",
                       "trace replay", "Learning loop", "Benchmark",
                       "[mem:", "source: fixture"):
            self.assertIn(needle, output)


if __name__ == "__main__":
    unittest.main()
