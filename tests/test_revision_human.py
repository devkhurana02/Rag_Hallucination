"""Unit checks and a second, independent count from the blinded aliases and raw exports."""

import csv
import unittest

from hhem_predict import load, lines, check
from revision_adjudicate import PATHS, REVIEW
from revision_human import (
    FINAL,
    RESOLUTION,
    OUT,
    ARMS,
    bounds,
    indicators,
    policy_summary,
    policy_rows,
    contrasts,
)


class RatingsTests(unittest.TestCase):
    def test_grounding_is_distinct_from_quality(self):
        label = dict(
            grounding="Supported",
            answer="None",
            coherence="Broken",
            detail="Bare answer",
        )
        flags = indicators(label)
        self.assertTrue(flags["supported"])
        self.assertFalse(flags["joint"])
        self.assertFalse(flags["joint_useful"])
        with self.assertRaises(ValueError):
            indicators(dict(label, answer="Unsure"))

    def test_risk_bounds(self):
        self.assertEqual(bounds(4, 1, 2), dict(risk_min=0.25, risk_max=0.75))
        self.assertIsNone(bounds(0, 0, 0)["risk_min"])
        with self.assertRaises(ValueError):
            bounds(4, 3, 2)

    def test_only_exact_key_and_text_count(self):
        label = dict(
            grounding="Unsupported",
            answer="Complete",
            coherence="Coherent",
            detail="Bare answer",
        )
        src = [
            dict(
                key=k,
                cluster=k,
                model="qwen",
                style="detailed",
                proposals={"prefix": dict(sha256=x)},
            )
            for k, x in [(1, "a"), (2, "a"), (3, "b")]
        ]
        arm = [dict(key=k, take=1, edit=1, residual=0) for k in [1, 2, 3]]
        result = policy_rows(
            src, {"prefix": arm}, {(1, "first"): "a", (3, "first"): "c"}, {"a": label}
        )
        self.assertEqual([r["bad"] for r in result["prefix"]], [1, None, None])
        self.assertEqual(policy_summary(result["prefix"])["unrated_edits"], 2)

    def test_paired_repeated_source(self):
        yes = indicators(
            dict(
                grounding="Supported",
                answer="Complete",
                coherence="Coherent",
                detail="Bare answer",
            )
        )
        no = dict(yes, supported=False, joint=False)
        rows = [
            dict(cluster=i, first=yes, selective=yes, original=no) for i in [1, 1, 2]
        ]
        for r in contrasts(rows):
            expected = (
                1
                if r["reference"] == "original"
                and r["metric"] in {"supported", "joint"}
                else 0
            )
            self.assertEqual((r["estimate"], r["lo"], r["hi"]), (expected,) * 3)


@unittest.skipUnless(
    (FINAL / "checksums.json").is_file(), "Requires the private adjudication archive"
)
class HumanReplayTests(unittest.TestCase):
    def test_raw_review_replay(self):
        check(load(FINAL / "input_hashes.json"))
        check(load(FINAL / "checksums.json"))
        ref = load(REVIEW / "private_key.json")
        fields = ("grounding", "answer", "coherence", "detail")
        a, b = [
            {
                ref[slot]["aliases"][x["id"]]: {k: x[k] for k in fields}
                for x in load(p)["records"]
            }
            for slot, p in zip("AB", PATHS)
        ]
        edits = {r["id"]: r["resolution"] for r in load(RESOLUTION)["records"]}
        self.assertEqual(set(edits), {h for h in a if a[h] != b[h]})
        final = {
            h: {k: a[h][k] if a[h][k] == b[h][k] else edits[h][k] for k in fields}
            for h in a
        }
        self.assertEqual(final, load(FINAL / "final_labels.json")["ratings"])
        with (FINAL / "quality.csv").open() as f:
            summary = {
                r["method"]: r
                for r in csv.DictReader(f)
                if (r["rater"], r["group"]) == ("final", "all")
            }
        for m in ARMS:
            rr = [
                final[h]
                for h, variants in ref["links"].items()
                for v in variants
                if v["variant"] == m
            ]
            self.assertEqual(len(rr), int(summary[m]["n"]))
            self.assertEqual(
                sum(r["grounding"] == "Supported" for r in rr),
                int(summary[m]["supported"]),
            )
            self.assertEqual(
                sum(
                    (r["grounding"], r["answer"], r["coherence"])
                    == ("Supported", "Complete", "Coherent")
                    for r in rr
                ),
                int(summary[m]["joint"]),
            )

    def test_release_ledger(self):
        human = load(FINAL / "final_labels.json")["ratings"]
        links = load(REVIEW / "private_key.json")["links"]
        actions = {
            tuple(r["key"]): r
            for r in lines(OUT / "decisions.jsonl")
            if r["key"][0] == "confirm400"
        }
        prior = load("reports/confirm400/evaluation/responses.json")
        with (FINAL / "policies.csv").open() as f:
            reports = {(r["budget"], r["method"]): r for r in csv.DictReader(f)}
        for budget in ["10", "15", "20", "25"]:
            for m in ["original", "selective", "first", "prefix", "clause"]:
                released = bad = unknown = 0
                outside_packet = []
                for r in prior:
                    key = ("confirm400", r["id"], r["model"], r["style"])
                    if r["predictions"]["combined"]["decisions"]["global"][budget] == 0:
                        released += 1
                        bad += int(r["label"] == "Unsupported")
                    elif m != "original":
                        p = actions[key]["proposals"][m]
                        if p["actions"][budget] == "revised":
                            released += 1
                            h = p["sha256"]
                            reviewed = any(
                                tuple(v["key"]) == key and v["variant"] != "original"
                                for v in links.get(h, [])
                            )
                            if h in human and not reviewed:
                                outside_packet.append((key, h))
                            unknown += int(not reviewed)
                            bad += int(
                                reviewed and human[h]["grounding"] == "Unsupported"
                            )
                # One Mistral opening duplicates a reviewed Qwen opening, across different
                # original answers. It was never enrolled as a Mistral comparison.
                self.assertEqual(len(outside_packet), int(m == "first"))
                for key, h in outside_packet:
                    self.assertEqual(key[2], "mistral")
                    self.assertEqual(links[h][0]["key"][2], "qwen")
                    self.assertEqual(links[h][0]["key"][1], key[1])
                report = reports[budget, m]
                self.assertEqual(
                    (released, bad, unknown),
                    tuple(
                        int(report[k])
                        for k in ["released", "unsupported_known", "unrated_edits"]
                    ),
                )


if __name__ == "__main__":
    unittest.main()
