"""Synthetic, offline safety checks for extractive revision and proxy measurement."""

import unittest
from unittest.mock import patch
from pathlib import Path
from revision_claims import prompt, sentences, text_hash, load
from revision_policy import annotate, propose, render, disposition, rule, gate, REPO
from revision_evaluate import project, summarize, paired


def parts(t, flags=(), marks=()):
    u = [
        dict(
            start=a,
            end=b,
            hhem=0.5 if j in flags else 0.02,
            sha256=text_hash(prompt("e", t[a:b])),
        )
        for j, (a, b) in enumerate(sentences(t))
    ]
    return annotate(dict(response=t, context="e", spans=marks), u)


class RevisionTests(unittest.TestCase):
    def test_offsets(self):
        x = " Dr. Smith measured 3.5 units. “How?” She showed the scale. "
        self.assertEqual(
            [x[a:b] for a, b in sentences(x)],
            ["Dr. Smith measured 3.5 units.", "“How?”", "She showed the scale."],
        )
        self.assertEqual(len(list(sentences("The U.S. Congress met."))), 1)

    def test_separated_supported_sentences_and_reference(self):
        x = "Rain fell. Snow arrived. It was cold. Roads remained open."
        u = parts(x, [1])
        p, _ = propose(x, u, "selective")
        self.assertEqual(p["response"], "Rain fell. Roads remained open.")
        self.assertEqual(render(x, p["ranges"]), p["response"])
        for arm in ["first", "prefix", "clause"]:
            self.assertEqual(propose(x, u, arm)[0]["response"], "Rain fell.")

    def test_no_edit_and_opening_block(self):
        t = "Alpha fell. Beta rose."
        self.assertEqual(propose(t, parts(t), "selective"), (None, "no_trigger"))
        self.assertEqual(
            propose(t, parts(t, [0]), "selective"), (None, "opening_suspect")
        )
        self.assertEqual(
            propose("Closed.", parts("Closed."), "first"), (None, "single")
        )
        z = "“Too soon. More was said.”"
        self.assertEqual(propose(z, parts(z), "first"), (None, "punctuation"))

    def test_clause(self):
        t = "The port opened in July, which made trade double."
        p = parts(t, marks=[dict(start=t.index("double"), end=len(t) - 1)])
        self.assertTrue(p[0]["suspect"])
        x, _ = propose(t, p, "clause")
        self.assertEqual(x["response"], "The port opened in July.")
        self.assertEqual(x["core"], x["response"])
        t = "The port opened in July, but only on weekends."
        self.assertIsNone(
            propose(
                t,
                parts(t, marks=[dict(start=t.index("only"), end=len(t) - 1)]),
                "clause",
            )[0]
        )

    def test_word_and_span_cost(self):
        t = "One. Two. Three."
        m = project(t, [[0, 4], [10, 16]], [dict(start=4, end=10)])
        self.assertEqual((m["left"], m["unmarked"], m["kept"]), (0, 2, 2))
        self.assertEqual(project(t, [[0, 4]], [dict(start=1, end=6)])["residual"], 1)
        self.assertIsNone(project(t, [[0, 4]], None)["residual"])
        with self.assertRaises(ValueError):
            project(t, [[0, 4], [2, 6]], [])

    def test_recheck_veto(self):
        base = dict(decisions={"15": 1})
        cand = dict(
            reason="proposed",
            lettuce=0.02,
            hhem=0.02,
            updated=dict(decisions={"15": 0}),
            fixed_length=base,
        )
        self.assertEqual(disposition(base, cand, "15"), "revised")
        self.assertEqual(disposition(base, cand, "15", True), "policy_withheld")
        for k, v in [("lettuce", 0.51), ("hhem", 0.5), ("core_hhem", 0.5)]:
            self.assertEqual(disposition(base, {**cand, k: v}, "15"), "failed_recheck")
        self.assertEqual(
            disposition(cand["updated"], dict(reason="single"), "15"), "unchanged"
        )

    def test_frozen_rules(self):
        self.assertEqual(rule(0.5, 0.5), 1)
        self.assertEqual(rule(0.1, None), -1)
        self.assertEqual(rule(0.16, 0.84), 0)
        self.assertEqual(gate(("benchmark", 1), 0.5, 5)["decisions"], {"native": 0})
        specs = [
            load(REPO / "configs/confirmatory.json")["combined"],
            load(REPO / "configs/live.json")["budgets"],
        ]
        with patch("revision_policy.policies", return_value=specs):
            self.assertEqual(gate(("shift", 1), 0.01, 5)["decisions"]["10"], -1)
            key = ("confirm400", "id", "qwen", "short")
            self.assertLess(gate(key, 0.02, 10)["p"], gate(key, 0.02, 100)["p"])

    def test_missing_outcomes_and_empty_risk(self):
        r = dict(
            key="a",
            cluster="a",
            decision=-1,
            take=0,
            y=1,
            words=12,
            out_words=0,
            edit=0,
            residual=None,
        )
        self.assertIsNone(summarize([r])["risk_low"])
        s = dict(r, take=1, edit=1, out_words=5, marks=None)
        a = summarize([s])
        self.assertEqual((a["risk_low"], a["risk_high"], a["unknown"]), (0, 1, 1))
        self.assertFalse(paired(dict(original=[r], selective=[s])))

    def test_paired_draws(self):
        rows = [
            dict(key=i, cluster=i // 2, take=1, residual=i % 2, edit=0)
            for i in range(8)
        ]
        result = paired(dict(original=rows, selective=rows))
        self.assertEqual(len(result), 3)
        for r in result:
            self.assertEqual(
                (r["clusters"], r["lo"], r["hi"], r["valid"]), (4, 0, 0, 5000)
            )


if __name__ == "__main__":
    unittest.main()
