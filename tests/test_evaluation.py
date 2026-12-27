import unittest
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

import numpy as np
from evaluate_shift import (
    BASE,
    OUTPUT,
    calibrate,
    choose,
    evaluate,
    execute,
    fit,
    measure,
    read,
    selection,
)
from collections import defaultdict


class EvaluationTests(TestCase):
    def test_metrics(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.0, 0.5, 0.5, 1.0])
        m = measure(y, p, p >= 0.5)
        self.assertAlmostEqual(m["auroc"], 0.875)
        self.assertAlmostEqual(m["ece"], 0)
        self.assertAlmostEqual(m["brier"], 0.125)
        self.assertAlmostEqual(m["f1"], 0.8)

    def test_no_feasible_policy(self):
        y = np.tile([0, 1], 10)
        policy = choose(y, np.full(20, 0.6), 0.1)
        self.assertEqual(policy["accepted"], 0)
        self.assertIsNone(policy["risk"])

    def test_policy_max_coverage(self):
        y = np.zeros(20)
        p = np.array([0.01] * 15 + [0.55] * 5)
        chosen = choose(y, p, 0.1)
        self.assertEqual(chosen["accepted"], 15)
        self.assertEqual(chosen["risk"], 0)
        self.assertEqual(selection(y, p, 0.5)["risk"], 0.25)

    def test_duplicates_and_sparse(self):
        with self.assertRaises(ValueError):
            fit(
                [
                    dict(source_id=1, target=i % 2, score=0.5, predicted=0)
                    for i in range(10)
                ],
                0.10,
            )
        with self.assertRaises(ValueError):
            fit(
                [
                    dict(source_id=i, target=1, score=0.5, predicted=0)
                    for i in range(10)
                ],
                0.10,
            )

    @unittest.skipUnless(Path("reports/shift_predictions.jsonl").is_file(), "Requires local reports/shift_predictions.jsonl")
    def test_simulated_labels_and_isolation(self):
        # Use real row shapes and scores but no human export.
        groups = defaultdict(list)
        for r in read(BASE):
            groups[r["source_id"]].append(r)
        simulated = {}
        for i, r in enumerate(read(OUTPUT)):
            label = (
                "Refusal"
                if i % 13 == 0
                else ("Unsupported" if i % 3 == 0 else "Supported")
            )
            simulated[r["source_id"]] = dict(label=label, spans=[])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            execute(simulated, groups, folder, 0.1, 20)
            policy = (folder / "policy.json").read_bytes()
            ElementTree.parse(folder / "risk.svg")
            self.assertEqual(len(list(read(folder / "decisions.jsonl"))), 150)
            result = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(
                result["original"]["raw"]["n"], 6 * result["qwen"]["raw"]["n"]
            )
            for key in groups:
                simulated[key]["label"] = "Supported"
            execute(simulated, groups, folder, 0.1, 20)
            self.assertEqual(policy, (folder / "policy.json").read_bytes())
            result = json.loads((folder / "metrics.json").read_text())
            self.assertIsNone(result["qwen"]["raw"]["auroc"])
