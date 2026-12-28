"""Sanity tests for paired analysis. No external files, weights or annotations."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from sklearn.metrics import roc_auc_score
import hhem_predict as model
from hhem_stats import weighted_auc, weights, at_coverage, overlap, paired_brier, stats
from hhem_cohorts import paired, detector_rows


class ComparisonTests(unittest.TestCase):
    def test_rank_with_repeated_clusters_and_ties(self):
        y = np.array([1, 0, 0, 1, 1, 0])
        p = np.array([0.8, 0.8, 0.1, 0.2, 0.2, 0.4])
        w = np.array(
            [
                [1, 1, 1, 1, 1, 1],
                [0, 0, 2, 2, 1, 1],
                [3, 3, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 0],
            ]
        )
        result = weighted_auc(y, p, w)
        for row, val in zip(w[:3], result[:3]):
            self.assertAlmostEqual(
                val, roc_auc_score(np.repeat(y, row), np.repeat(p, row))
            )
        self.assertTrue(np.isnan(result[-1]))

    def test_shared_draws(self):
        rows = [dict(cluster=x) for x in ("a", "b", "c")]
        one, idx = weights(rows)
        six, indices = weights(list(reversed(rows * 6)))
        self.assertTrue(np.array_equal(one, six))
        self.assertTrue(np.array_equal(one[:, idx], six[:, indices[:3]][:, ::-1]))

    def test_coverage_counts_flags_separately(self):
        rows = [
            dict(key=[str(i)], target=y, cluster=i) for i, y in enumerate([1, 0, 0, 1])
        ]
        r = at_coverage(rows, [0.01, 0.98, 0.55, 0.57], 0.5)
        self.assertEqual(
            (r["errors"], r["released"], r["unsupported_releases"]), (2, 1, 1)
        )
        self.assertIsNone(
            at_coverage(rows, [0.9, 0.88, 0.6, 0.5], 0.5)["release_error"]
        )

    def test_same_scores_have_zero_difference(self):
        rows = [dict(target=0, cluster="a"), dict(target=1, cluster="b")]
        result = paired_brier(rows, [0.1, 0.2], [0.1, 0.2])
        self.assertEqual(result["ci95"], [0, 0])

    def test_score_direction_and_alignment(self):
        key = ("shift", "x")
        det = dict(score=0.5, predicted=0)
        row = paired(key, "x", 1, det, {key: {"score": 0.5}})
        self.assertEqual(detector_rows([row], "hhem")[0]["predicted"], 1)
        self.assertEqual(detector_rows([row], "lettuce")[0]["predicted"], 0)
        with self.assertRaises(KeyError):
            paired(key, "x", 1, det, {("shift", "y"): {"score": 0.4}})
        self.assertEqual(overlap([row])["unsupported"]["hhem_only"], 1)
        with self.assertRaises(ValueError):
            stats([0], [np.nan], [0])

    @patch("hhem_predict.prepare", return_value={("test", "a"): "A"})
    def test_prediction_guard(self, _):
        row = dict(
            key=["test", "a"],
            sha256=model.text_hash("A"),
            tokens=3,
            score=0.2,
            consistent=0.8,
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "raw.jsonl"
            path.write_text(json.dumps(row))
            self.assertEqual(len(model.verify(path)), 1)
            for bad in [
                [],
                [row, row],
                [dict(row, target=1)],
                [dict(row, tokens=0)],
                [dict(row, sha256="changed")],
                [dict(row, score=0.7)],
            ]:
                path.write_text("\n".join(map(json.dumps, bad)))
                with self.assertRaises(ValueError):
                    model.verify(path)
