"""Check the consistency of the published evidence without private files."""
import csv
import json
import unittest
from pathlib import Path


def load(name):
    return json.loads(Path(name).read_text())


class EvidenceTests(unittest.TestCase):
    def test_policies(self):
        with Path("experiments/comparison.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 832)
        counts = {}
        for row in rows:
            def count(field):
                return int(row[field])
            self.assertEqual(count("flags") + count("released"), count("decided"))
            self.assertEqual(count("abstained") + count("decided"), count("n"))
            if count("decided"):
                self.assertAlmostEqual(float(row["risk"]), count("errors") / count("decided"))
            if row["stage"] == "confirmation" and row["group"] in (
                "qwen <=25", "qwen >25", "mistral <=25", "mistral >25"
            ):
                key = row["model"], row["policy"], row["budget_percent"]
                counts.setdefault(key, []).append(row["meets_empirical_constraints"] == "True")
        self.assertEqual(len(counts), 32)
        for groups in counts.values():
            self.assertEqual(len(groups), 4)
            self.assertFalse(all(groups))

    def test_brier_and_bins(self):
        data = load("experiments/summary.json")
        for name, bins in data["bins"].items():
            self.assertEqual(sum(b["n"] for b in bins), 399)
            self.assertEqual(sum(b["positive"] for b in bins), 186)
            ece = sum(abs(b["total"] - b["positive"]) for b in bins) / 399
            self.assertAlmostEqual(data["models"][name]["ece"], ece)
        delta = data["models"]["combined"]["brier"] - data["models"]["score"]["brier"]
        self.assertAlmostEqual(delta, data["primary"]["combined_minus_score_brier"])

    def test_frozen_cuts(self):
        for name, model in load("configs/confirmatory.json").items():
            self.assertEqual(len(model["fit"]["coef"]), len(model["features"]))
            for budget, rule in model["rules"]["global"]["all"].items():
                self.assertTrue(.5 <= rule["cut"] <= 1)
                self.assertLessEqual(100 * rule["errors"], int(budget) * rule["decided"])
                self.assertLessEqual(100 * rule["bad"], int(budget) * rule["released"])
