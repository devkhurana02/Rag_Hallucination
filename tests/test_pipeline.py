from unittest import TestCase
from unittest.mock import Mock
from prepare import qa_rows
from baseline import evaluate


class Pipeline(TestCase):
    sources = {"a": dict(task_type="QA", source_info=dict(question="When?", passages="2015"))}
    row = dict(source_id="a", split="train", id="1", response="2018", model="fixture",
               labels=[dict(start=0, end=4, text="2018")])

    def test_alignment(self):
        good, bad = qa_rows(self.sources, [self.row, dict(self.row, id="2", response="2017")])
        self.assertTrue(good["span_alignment"])
        self.assertFalse(bad["span_alignment"])

    def test_leakage(self):
        with self.assertRaises(ValueError):
            list(qa_rows(self.sources, [self.row, dict(self.row, id="2", split="test")]))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            list(qa_rows(self.sources, [self.row, self.row]))

    def test_detector_interface(self):
        detector = Mock()
        detector.predict.return_value = []
        result, = evaluate(detector, qa_rows(self.sources, [self.row]))
        self.assertEqual((result["target"], result["predicted"]), (1, 0))
        detector.predict.assert_called_once_with(context=["2015"], question="When?",
                                                 answer="2018", output_format="spans")


class Scoring(TestCase):
    def test_ignore_separator(self):
        from benchmark import score
        tokens = [dict(prob=0.2, pred=0), dict(prob=0.99, pred=1)]
        self.assertEqual(score(tokens, [(0, 2)], "OK"), (0.2, []))

    def test_spans(self):
        from benchmark import score
        tokens = [dict(prob=p, pred=int(p > .5)) for p in [.8, .9, .2, .7, .99]]
        value, spans = score(tokens, [(0, 1), (2, 3), (4, 5), (6, 7)], "a b c d")
        self.assertEqual(value, .9)
        self.assertEqual([s["text"] for s in spans], ["a b", "d"])

    def test_misalignment(self):
        from benchmark import score
        with self.assertRaises(ValueError):
            score([], [(0, 1)], "a")
