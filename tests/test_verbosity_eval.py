import unittest
from pathlib import Path
from unittest import TestCase
from tempfile import TemporaryDirectory
import numpy as np
from sklearn.metrics import roc_auc_score
from verbosity_eval import (
    ARMS,
    inputs,
    integrity,
    load,
    reviews,
    evaluate,
    ROOT,
    save,
    Path,
    report,
)


@unittest.skipUnless(Path("data/verbosity/detector/predictions.jsonl").is_file(), "Requires local data/verbosity/detector/predictions.jsonl")
class Pilot(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = inputs()
        cls.pred = integrity()

    def test_bootstrap_and_interaction(self):
        labels = {}
        for i, s in enumerate(sorted({k[0] for k in self.rows})):
            for arm, limit in zip(ARMS, [8, 12, 4, 16]):
                labels[s, *arm] = dict(
                    label="Unsupported" if i < limit else "Supported"
                )
        result = evaluate(self.rows, labels, self.pred)
        group = result["matched"]
        self.assertEqual(group["n"], 32)
        effect = next(
            v for k, v in group["contrasts"].items() if k.startswith("Interaction")
        )
        self.assertEqual(effect["unsupported_rate"]["estimate"], 0.25)
        self.assertEqual(effect["unsupported_rate"]["valid"], 2000)
        for arm in ARMS:
            ids = [k for k in labels if k[1:] == arm]
            estimate = group["arms"][" ".join(arm)]["metrics"]["maximum_auc"][
                "estimate"
            ]
            self.assertAlmostEqual(
                estimate,
                roc_auc_score(
                    [labels[k]["label"] == "Unsupported" for k in ids],
                    [self.pred[k]["score"] for k in ids],
                ),
            )

    def test_refusal_and_sparse(self):
        labels = {k: dict(label="Supported") for k in self.rows}
        labels[next(iter(labels))]["label"] = "Refusal"
        result = evaluate(self.rows, labels, self.pred, 100)
        self.assertEqual(result["matched"]["n"], 31)
        for arm in result["matched"]["arms"].values():
            self.assertIsNone(arm["metrics"]["maximum_auc"]["estimate"])
            self.assertIsNone(arm["metrics"]["raw_recall"]["estimate"])
        self.assertIsNone(
            evaluate(
                self.rows, {k: dict(label="Refusal") for k in labels}, self.pred, 100
            )["matched"]
        )

    def test_adjudicate(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for slot, mapping in load(ROOT / "private_key.json").items():
                path = Path(tmp) / slot
                records = [
                    dict(source_id=x, label="Supported", spans=[])
                    for x in mapping["keys"]
                ]
                if slot == "B":
                    records[0]["label"] = "Unsure"
                save(path, dict(run=mapping["run"], records=records))
                paths.append(path)
            labels, stats, pending = reviews(paths, self.rows)
            self.assertIsNone(labels)
            self.assertEqual(len(pending["records"]), 1)
            resolved = Path(tmp) / "resolved.json"
            pending["records"][0]["label"] = "Supported"
            save(resolved, pending)
            labels, stats, pending = reviews(paths, self.rows, resolved)
            self.assertIsNone(pending)
            self.assertEqual(len(labels), 128)
            self.assertIn(
                "32 complete questions",
                report(evaluate(self.rows, labels, self.pred, 50), stats),
            )
