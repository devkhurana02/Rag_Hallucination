from unittest import TestCase
from verbosity_review import decode, compare
from verbosity_generate import prompt
from verbosity_package import form


class ReviewTests(TestCase):
    def setUp(self):
        self.key = ("item", "model", "style")
        self.record = dict(
            source_id="opaque",
            label="Unsupported",
            spans=[dict(start=2, end=6, text="2018")],
        )
        self.export = dict(run="v1", records=[self.record])
        self.mapping = {"A": dict(run="v1", keys={"opaque": self.key})}

    def parse(self):
        return decode(self.export, "A", self.mapping, {self.key: "😀 2018"})

    def test_compare(self):
        result = compare(self.parse(), self.parse())
        self.assertEqual(result["character_micro_f1"], 1)
        self.assertIsNone(result["kappa"])

    def test_wrong_review(self):
        self.export["run"] = "v2"
        with self.assertRaises(ValueError):
            self.parse()

    def test_duplicates(self):
        self.export["records"] *= 2
        with self.assertRaises(ValueError):
            self.parse()

    def test_overlap(self):
        self.record["spans"] *= 2
        with self.assertRaises(ValueError):
            self.parse()

    def test_form_escape(self):
        self.assertNotIn(
            "</script>injected", form([dict(context="</script>injected")], "A", "key")
        )

    def test_prompt(self):
        r = dict(question="Why?", context="This is the evidence.")
        self.assertEqual(
            prompt(r, "short").split("Do not invent")[1],
            prompt(r, "detailed").split("Do not invent")[1],
        )
