"""Check supplemental analysis with artificial decisions, independently of the archive."""
import unittest

import numpy as np

from quality_final import rates, edit_pairs, ranking_pool, interval


def row(model, key, returned=True, base=False, refusal=False):
    return dict(model=model, words=12, refusal=refusal, base=base,
                outputs={"original": key}, decisions={"ranked": key if returned else None})


class QualityAudit(unittest.TestCase):
    def setUp(self):
        good = dict(grounding="Supported", answer="Complete", coherence="Coherent",
                    detail="Useful explanation")
        self.labels = dict(good=good, bad=dict(good, grounding="Unsupported"),
                           bare=dict(good, detail="Bare answer"))

    def test_separate_denominators(self):
        group = [row("qwen", "bare", base=True), row("qwen", "bad"),
                 row("qwen", "good", False)]
        _, values = rates(group, self.labels, "ranked", np.array([[1, 1, 1], [0, 0, 3]]))
        self.assertEqual(values["joint_per_input"][0], 1/3)
        self.assertEqual(values["joint_useful_per_input"][0], 0)
        self.assertEqual(values["unsupported_share"][0], 1/2)
        self.assertEqual(values["added_risk"][0], 1)
        self.assertTrue(np.isnan(values["unsupported_share"][1]))
        self.assertEqual(interval(values["unsupported_share"])["valid_draws"], 0)

    def test_ranking_keeps_generator_quota_and_frozen_cases(self):
        rows = [row("qwen", "good"), row("qwen", "bare", False),
                row("mistral", "bad", base=True), row("mistral", "good", False),
                row("mistral", "good", False, refusal=True)]
        combined = ranking_pool(rows, self.labels)[0]
        self.assertEqual(combined["eligible"], 4)
        self.assertEqual(combined["supported"], 3)
        self.assertEqual(combined["max_supported"], 1)
        self.assertEqual(combined["min_unsupported"], 1)

    def test_common_edits_only(self):
        pair = dict(quality="bad", first="bare")
        rows = [dict(quality_extension=True, outputs=pair, decisions=pair),
                dict(quality_extension=True, outputs=pair, decisions=dict(first=None, quality="bad"))]
        items = dict(bare=dict(response="A."), bad=dict(response="A. B."))
        records = list(edit_pairs(rows, self.labels, items, "all"))
        joint = [r for r in records if r["metric"] == "joint"]
        self.assertEqual([r["first_only"] for r in joint], [2, 1])
        self.assertEqual([r["quality_only"] for r in joint], [0, 0])
