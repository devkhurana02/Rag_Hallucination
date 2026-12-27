from unittest import TestCase
from unittest.mock import Mock, patch
from threading import Lock
from live import Pipeline, REFUSAL, decide, highlight, policies
from evaluate_shift import calibrate
import numpy as np


class LiveTests(TestCase):
    def setUp(self):
        self.pipe = Pipeline.__new__(Pipeline)
        self.pipe.lock = Lock()
        self.pipe.search = Mock()
        self.pipe.search.find.return_value = [dict(similarity=0.8, text="Evidence")] * 3
        self.pipe.detect = Mock()

    def test_escaped_spans(self):
        self.assertEqual(
            highlight("<b>2018", [dict(start=3, end=7, text="2018")]),
            "&lt;b&gt;<mark>2018</mark>",
        )
        with self.assertRaises(ValueError):
            highlight("abc", [dict(start=0, end=3, text="bad")])

    def test_scoring_matches_research(self):
        for policy in policies().values():
            for score in (0, 0.01, 0.1, 0.9, 1):
                name, p, _ = decide(dict(score=score), policy)
                expected = calibrate(policy, np.array([score]))[0]
                self.assertAlmostEqual(expected, p)
                self.assertEqual(
                    name,
                    (
                        "Abstain"
                        if policy["abstain_all"]
                        or max(expected, 1 - expected) < policy["upper"]
                        else ("Flagged" if expected >= 0.5 else "Supported")
                    ),
                )

    @patch("live.generate")
    def test_skip(self, g):
        self.pipe.search.find.return_value = []
        self.assertIn("skipped", self.pipe.ask("Question")["reason"])
        g.assert_not_called()

    @patch("live.generate")
    def test_fail_closed(self, g):
        for answer, truncated in [(REFUSAL, False), ("", False), ("Partial", True)]:
            g.return_value = dict(answer=answer, truncated=truncated)
            self.assertEqual(
                decide(self.pipe.ask("Question"), policies()[25])[:2], ("Abstain", None)
            )
        self.pipe.detect.assert_not_called()
        g.return_value = dict(answer="Long", truncated=False)
        self.pipe.detect.side_effect = ValueError("Context too long")
        self.assertEqual(
            decide(self.pipe.ask("Question"), policies()[15])[:2], ("Abstain", None)
        )

    def test_invalid_question(self):
        for q in ("  ", "x"*501):
            with self.assertRaises(ValueError):
                self.pipe.ask(q)
        self.pipe.search.find.assert_not_called()

    def test_boundary_and_probability(self):
        policy = dict(slope=1, intercept=0, upper=.75, abstain_all=False)
        for raw,label in [(.25,"Supported"),(.75,"Flagged"),(.5,"Abstain"),(0,"Supported"),(1,"Flagged")]:
            result,p,_ = decide(dict(score=raw),policy)
            self.assertEqual(result,label)
            self.assertTrue(0 < p < 1)

    @patch('live.generate',side_effect=OSError())
    def test_unavailable_generator(self, generate):
        result=self.pipe.ask("Example question")
        self.assertEqual(decide(result,policies()[15])[:2],("Abstain",None))
        self.pipe.detect.assert_not_called()
