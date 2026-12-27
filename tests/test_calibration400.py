import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import calibration400 as c
import numpy as np


class CalibrationTests(unittest.TestCase):
    def test_sparse_or_empty(self):
        for n in (0, 4):
            rules = c.thresholds(np.zeros(n, bool), np.zeros(n))
            self.assertTrue(all(v is None for v in rules.values()))
        s = c.selective(np.array([True]), np.array([-1]), 15)
        self.assertIsNone(s["risk"])
        self.assertIsNone(s["release_error"])
        self.assertFalse(s["meets_empirical_constraints"])

    def test_release_constraint(self):
        # Two errors in ten releases pass the 10% overall budget but fail release control.
        y = np.array([True] * 12 + [False] * 8)
        p = np.array([0.99] * 10 + [0.01] * 10)
        rules = c.thresholds(y, p)
        self.assertIsNone(rules[10])
        self.assertEqual(rules[20]["bad"], 2)
        self.assertTrue(all(v is None for v in c.thresholds(y, np.ones(20)).values()))

    def test_article_folds(self):
        g = np.repeat(np.arange(15), 8)
        for tr, va in c.folds(g, 5):
            self.assertTrue(set(g[tr]).isdisjoint(g[va]))
            for a, b in c.folds(g[tr], 4):
                self.assertTrue(set(g[tr][a]).isdisjoint(g[tr][b]))

    @unittest.skipUnless(Path("reports/calibration400/checksums.json").is_file(), "Requires local reports/calibration400/checksums.json")
    def test_pipeline(self):
        data = c.validate_sources()
        mapping = c.load(c.ROOT / "private_key.json")
        ids = {k: i for i, k in enumerate(sorted(data))}
        mock = {k: {"score": 0.1 if i % 3 else 0.9} for k, i in ids.items()}
        with c.TemporaryDirectory() as tmp, patch.object(
            c, "frozen", return_value=mock
        ) as detector, redirect_stdout(StringIO()):
            out = c.Path(tmp)
            paths = [out / "a.json", out / "b.json"]
            for slot, path in zip("AB", paths):
                records = []
                for alias, key in mapping[slot]["keys"].items():
                    i = ids[tuple(key)]
                    r = dict(source_id=alias, label="Supported", spans=[])
                    if i == 0 and slot == "B":
                        r["label"] = "Unsure"
                    elif i == 1:
                        r["label"] = "Refusal"
                    elif i % 3 == 0:
                        text = data[tuple(key)]["response"]
                        r.update(
                            label="Unsupported",
                            spans=[dict(start=0, end=len(text), text=text)],
                        )
                    records.append(r)
                c.save(path, dict(run=mapping[slot]["run"], records=records))
            c.analyze(paths, out=out)
            with self.assertRaises(ValueError):
                c.analyze(paths, train=True, out=out)
            task = c.load(next(out.glob("adjudicate*.json")))
            self.assertEqual(len(task["records"]), 1)
            task["records"][0].update(label="Supported", spans=[])
            resolved = out / "resolved.json"
            c.save(resolved, task)
            c.analyze(paths, resolved, out=out)
            detector.assert_not_called()
            c.analyze(paths, resolved, True, out)
            d = out / "development"
            self.assertEqual(len(c.load(d / "held_out.json")), 399)
            self.assertEqual(len(c.load(d / "refusals.json")), 1)
            models = c.load(d / "models.json")
            self.assertEqual(set(models), set(c.FEATURES))
            self.assertEqual(set(models["combined"]["rules"]["subgroup"]), set(c.BANDS))
            with self.assertRaises(FileExistsError):
                c.analyze(paths, resolved, True, out)
