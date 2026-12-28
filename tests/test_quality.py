"""Regression tests for fresh revision, ranking and independent reviews."""

import copy, json, shutil, subprocess, unittest
from collections import Counter
from quality_policy import (
    assess,
    choose,
    options,
    select,
    unsafe,
    verified,
    explicit_refusal,
)
from revision_claims import sentences
from revision_policy import render, fingerprint
from quality_common import REPO, OUT, load, guard, verify_stage
from quality_review import packet, audit, REVIEW
from quality_compare import assemble, RESULT, describe
from quality_human import human_metrics, common_edits
from revision_review import FIELDS, decode
from tests.test_revision_review import TEST, STUB


class RuleTests(unittest.TestCase):
    def test_guards(self):
        ctx = "The rate was low in 2012."
        self.assertEqual(unsafe("The rate was very low.", ctx), "unanchored_degree")
        self.assertEqual(unsafe("The rate changed in 2020.", ctx), "new_number")
        self.assertEqual(
            unsafe("They communicate in several ways.", ctx), "empty_lead_in"
        )
        self.assertTrue(explicit_refusal("Unable to answer based on given passages."))
        self.assertFalse(explicit_refusal("The rate was low in 2012."))
        self.assertIsNone(unsafe(ctx, ctx))
        self.assertFalse(verified(0.50001, 0.1))
        self.assertFalse(verified(0.1, 0.5))

    def test_exact_edits_and_gaps(self):
        src = dict(
            context="The rainfall flooded the city. A bridge blocked river traffic.",
            question="What happened after the storm?",
            response="The rainfall flooded the city. A bridge blocked river traffic. It was closed for repairs.",
        )
        text = src["response"]
        parts = [
            dict(start=a, end=b, suspect=False, hhem=0.1) for a, b in sentences(text)
        ]
        choices = options(text, parts)
        self.assertEqual(len(choices), 3)
        for p in choices:
            self.assertEqual(p["response"], render(text, p["ranges"]))
        for j, why in enumerate(["eligible", "eligible", "orphan_reference"]):
            reason, score = assess(src, parts, choices[j], lambda a, b: 0.61)
            self.assertEqual(reason, why)
            choices[j].update(
                quality_check=reason, relevance_score=score, lettuce=0.1, hhem=0.1
            )
        self.assertEqual(choose(choices, "quality"), choices[1])
        self.assertEqual(choose(choices, "first"), choices[0])
        choices[1]["lettuce"] = 0.9
        self.assertEqual(choose(choices, "quality"), choices[0])
        choices[0]["hhem"] = 0.5
        self.assertIsNone(choose(choices, "quality"))
        self.assertIsNone(choose(choices, "first"))
        self.assertEqual(options(text, [parts[0]]), [])

    def test_matching(self):
        rows = []
        p = dict(hhem=0.1, lettuce=0.2, length_gate=False)
        for name in ["qwen", "mistral"]:
            for i in range(6):
                rows.append(
                    dict(
                        model=name,
                        id=str(i),
                        base=i == 0,
                        refusal=i == 1,
                        risk=1 - i * 0.1,
                        first=p if i in (2, 3, 4) else None,
                        quality=p if i in (3, 4) and name == "qwen" else None,
                        policies={},
                    )
                )
        select(rows)
        for name, expected in [("qwen", 3), ("mistral", 1)]:
            group = [r for r in rows if r["model"] == name]
            for method in ("first", "quality", "ranked"):
                self.assertEqual(
                    sum(bool(r["policies"][method]) for r in group), expected
                )
            self.assertFalse(any(group[1]["policies"].values()))
            self.assertEqual(set(group[0]["policies"].values()), {"original"})
        self.assertEqual(rows[5]["policies"]["ranked"], "original")
        self.assertIsNone(rows[5]["policies"]["quality"])

    def test_denominator(self):
        rr = []
        for m in ("qwen", "mistral"):
            for i in range(3):
                rr.append(
                    dict(
                        model=m,
                        article=str(i),
                        base=i == 0,
                        decisions={
                            a: ("s" if i == 0 else "b" if i == 1 else None)
                            for a in [
                                "first",
                                "quality",
                                "ranked",
                                "first_natural",
                                "quality_natural",
                                "ranked_natural",
                            ]
                        },
                    )
                )
        good = dict(
            grounding="Supported",
            answer="Complete",
            coherence="Coherent",
            detail="Bare answer",
        )
        metrics, effects = human_metrics(
            rr, {"s": good, "b": dict(good, grounding="Unsupported")}
        )
        self.assertEqual(metrics[0]["joint_per_input"], 1 / 3)
        self.assertEqual(metrics[0]["added_risk"], 1)
        self.assertEqual(metrics[0]["unsupported_share"], 0.5)
        self.assertEqual(effects[0]["estimate"], 0)


def packet_check(case, html, key, slot):
    data = json.loads(html.split('id="dataset">')[1].split("</script>")[0])
    for r in data["items"]:
        case.assertEqual(set(r), {"id", "question", "context", "response"})
    script = html.split("<script>")[1].split("</script>")[0]
    stub = STUB + "\nconst confirm=()=>true;\n"
    sim = TEST.replace("revision-", "quality-")
    raw = subprocess.check_output(
        ["node"],
        input="const DATA=" + json.dumps(data) + ";\n" + stub + script + sim,
        text=True,
    )
    payload = json.loads(raw)
    case.assertEqual(
        set(decode(payload, key[slot])), set(key[slot]["aliases"].values())
    )
    with case.assertRaises(ValueError):
        decode(payload, key["A" if slot == "B" else "B"])
    with case.assertRaises(ValueError):
        decode(
            dict(payload, records=payload["records"] + [payload["records"][0]]),
            key[slot],
        )


class PacketTests(unittest.TestCase):
    @unittest.skipUnless(
        (OUT / "review.lock.json").exists(), "Requires fresh private archive"
    )
    def test_private_scoring_with_temporary_ratings(self):
        """Replay one disagreement through adjudication without saving any study labels."""
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        import sys
        import quality_human as q

        refs = load(REVIEW / "private_key.json")
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            for slot in "AB":
                ref = refs[slot]
                rr = [
                    dict(
                        id=alias,
                        grounding="Supported",
                        answer="Complete",
                        coherence="Coherent",
                        detail="Bare answer",
                        notes="test only",
                    )
                    for alias in ref["aliases"]
                ]
                if slot == "B":
                    rr[6]["detail"] = "Unsure"
                q.save(dest / slot, dict(run=ref["run"], records=rr))
            argv = ["quality_human.py", str(dest / "A"), str(dest / "B")]
            with patch.object(q, "OUT", dest), patch.object(sys, "argv", argv):
                q.main()
                stats, pub, _ = q.review([dest / "A", dest / "B"])
                self.assertEqual(stats["pending_fields"], 1)
                r = pub["items"][0]
                q.save(
                    dest / "C",
                    dict(
                        run=pub["run"],
                        records=[dict(id=r["id"], resolution=r["review_a"])],
                    ),
                )
                with patch.object(sys, "argv", argv + ["--resolved", str(dest / "C")]):
                    q.main()
                final = next(dest.glob("human-*/final"))
                self.assertEqual(
                    set(load(final / "labels.json")), set(load(RESULT / "items.json"))
                )
                summary = load(RESULT / "summary.json")["all"]
                self.assertEqual(
                    load(final / "common_edits.json")["distinct"]["n"],
                    summary["shared_edits"] - summary["identical"],
                )
                self.assertTrue((final / "paired.csv").is_file())

    @unittest.skipUnless(shutil.which("node"), "Requires Node")
    def test_templates(self):
        items = [
            dict(
                question=f"Question {j//3}",
                context="Evidence",
                response=f"Response {j}",
            )
            for j in range(9)
        ]
        public = {}
        refs = {}
        for slot in "AB":
            public[slot], refs[slot] = packet({fingerprint(r): r for r in items}, slot)
        for slot in "AB":
            html = (
                (REPO / "quality_review.html")
                .read_text()
                .replace("__DATA__", json.dumps(public[slot]))
            )
            # Original forms use the more specific data token.
            html = html.replace("__REVIEW_DATA__", json.dumps(public[slot]))
            packet_check(self, html, refs, slot)

    @unittest.skipUnless(
        (OUT / "review.lock.json").exists(), "Requires fresh private archive"
    )
    def test_full_replay(self):
        guard()
        for stage in ("review", "comparison"):
            verify_stage(stage)
        ledger, items = assemble()
        self.assertEqual(ledger, load(RESULT / "ledger.json"))
        self.assertEqual(items, load(RESULT / "items.json"))
        refs = load(REVIEW / "private_key.json")
        gaps = audit(items, refs)
        self.assertGreater(min(gaps.values()), 1)
        self.assertEqual(set(items), {v for r in ledger for v in r["outputs"].values()})
        for slot in "AB":
            packet_check(
                self, (REVIEW / f"Reviewer_{slot}.html").read_text(), refs, slot
            )


if __name__ == "__main__":
    unittest.main()
