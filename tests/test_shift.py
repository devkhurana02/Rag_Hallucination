import unittest
from pathlib import Path
import json
from hashlib import sha256
from tempfile import TemporaryDirectory
from unittest import TestCase
from generate_shift import inputs
from validate_review import validate


class ReviewTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"answers.jsonl"
        self.path.write_text(json.dumps(dict(source_id="a", response="😀 2018")))
        self.record = dict(source_id="a", label="Unsupported",
                           spans=[dict(start=2, end=6, text="2018")])
        self.review = dict(run="grounding-"+sha256(self.path.read_bytes()).hexdigest(),
                           records=[self.record])

    def test_offsets(self):
        self.assertEqual(validate(self.review, self.path), {"Unsupported":1})

    def test_mismatched_span(self):
        self.record["spans"][0]["start"] = 3
        with self.assertRaises(ValueError):
            validate(self.review, self.path)

    def test_duplicate(self):
        self.review["records"].append(self.record)
        with self.assertRaises(ValueError):
            validate(self.review, self.path)

    def test_wrong_run(self):
        self.review["run"] = "other"
        with self.assertRaises(ValueError):
            validate(self.review, self.path)

    def test_wrong_label(self):
        self.record["label"] = "Supported"
        with self.assertRaises(ValueError):
            validate(self.review, self.path)

    @unittest.skipUnless(Path("reports/shift_manifest.json").is_file(), "Requires local reports/shift_manifest.json")
    def test_manifest(self):
        rows, counts = inputs()
        self.assertEqual(len(rows), 250)
        self.assertEqual(sum(counts.values()), 15090)
        self.assertEqual(len({(r["question"],r["context"]) for r in rows}), 250)
