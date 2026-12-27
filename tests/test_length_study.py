from unittest import TestCase
from itertools import combinations
import numpy as np
from length_study import pool, expected_max, pair_auc, within, measures
from probe_length import extend


class LengthChecks(TestCase):
    def test_sample_expectation(self):
        p = [0.1, 0.2, 0.9, 0.9, 0.4]
        for k in range(1, len(p) + 1):
            self.assertAlmostEqual(
                expected_max(p, k), np.mean([max(x) for x in combinations(p, k)])
            )

    def test_pool(self):
        self.assertEqual(pool([0.1, 0.9])["top3"], 0.5)
        self.assertEqual(pool([0.1, 0.9])["density"], 0.5)
        self.assertEqual(pool([0] * 10 + [1])["top10pct"], 0.5)
        with self.assertRaises(ValueError):
            pool([float("nan")])

    def test_conditioning(self):
        rows = [
            dict(target=t, words=n, tokens=n, scores=dict(s=x))
            for n, t, x in [(10, 1, 0.6), (10, 0, 0.6), (12, 0, 0.4), (50, 0, 0.9)]
        ]
        self.assertAlmostEqual(within(rows)["words_125"]["s"]["auc"], 0.75)
        self.assertEqual(within(rows)["exact_words"]["s"]["pairs"], 1)
        self.assertEqual(within(rows[:1])["exact_words"]["s"]["auc"], None)

    def test_extend(self):
        s = extend("One two three.", "passage 1:" + "a word " * 70)
        self.assertEqual(len(s.split()), 100)
        self.assertTrue(s.startswith("One two three.\n"))
