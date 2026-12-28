"""Check the public research tables using Python's standard library only."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "opening/human_final"
ARMS = ("adaptive", "verified", "quality", "first", "ranked")


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rate(value, numerator, denominator, message):
    if not denominator:
        check(value == "", message)
    else:
        check(math.isclose(float(value), numerator / denominator, abs_tol=1e-12), message)


def check_studies():
    cfg = ROOT.parent / "configs/confirmatory.json"
    frozen = ROOT.parent / "data/confirm400/frozen/models.json"
    check(cfg.read_bytes() == frozen.read_bytes(), "Published calibration parameters differ")
    for copy, original in {
        "calibration": "comparison.csv",
        "detectors": "hhem/raw.csv",
        "revision": "revision/human_final/quality.csv",
        "quality": "quality/human_final/quality.csv",
        "verified": "claim_verify/human_final/outcomes.csv",
    }.items():
        check(rows(FINAL / f"project-{copy}.csv") == rows(ROOT / original), original)
    for r in rows(ROOT / "hhem/raw.csv"):
        tp, fp, fn, tn = (int(r[k]) for k in ("tp", "fp", "fn", "tn"))
        check(tp + fp + fn + tn == int(r["n"]), "Detector denominator")
        check(tp + fn == int(r["positives"]), "Detector labels")
        rate(r["f1"], 2 * tp, 2 * tp + fp + fn, "Detector F1")
    for r in rows(ROOT / "comparison.csv"):
        check(int(r["flags"]) + int(r["released"]) == int(r["decided"]), "Decisions")
        check(int(r["decided"]) + int(r["abstained"]) == int(r["n"]), "Coverage")


def check_opening():
    agreement = rows(FINAL / "agreement_intervals.csv")
    check(len(agreement) == 4, "Review dimensions")
    check(sum(int(r["matches"]) for r in agreement) == 1677, "Agreed fields")
    check(sum(int(r["to_resolve"]) for r in agreement) == 135, "Adjudication")
    for r in agreement:
        rate(r["agreement"], int(r["matches"]), 453, r["dimension"])
    outcomes = rows(FINAL / "outcomes.csv")
    totals = {(r["group"], r["policy"]): r for r in outcomes}
    check(len(outcomes) == len(totals) == 90, "Policy count")
    for key, r in totals.items():
        n, returned, bad, passed, useful = (
            int(r[k]) for k in ("inputs", "returned", "unsupported", "joint", "joint_useful")
        )
        check(0 <= useful <= passed <= returned - bad <= returned <= n, key)
        rate(r["coverage"], returned, n, key)
        rate(r["unsupported_share"], bad, returned, key)
        rate(r["joint_per_input"], passed, n, key)
        rate(r["joint_useful_per_input"], useful, n, key)
    for group, quota in (("all", 37), ("qwen", 13), ("mistral", 24)):
        for m in ARMS:
            check(int(totals[group, m]["returned"]) == quota, (group, m))
    for m, expected in zip(ARMS, [(31, 0, 5), (30, 8, 6), (30, 11, 6), (30, 6, 5), (22, 6, 14)], strict=True):
        r = totals["all", m]
        check(tuple(int(r[k]) for k in ("joint", "joint_useful", "unsupported")) == expected, m)
    comparisons = rows(FINAL / "paired.csv")
    check(len(comparisons) == 280, "Paired comparison count")
    for r in comparisons:
        left, right = [totals[r["group"], r[k]][r["metric"]] for k in ("policy", "reference")]
        if left and right:
            rate(r["estimate"], float(left) - float(right), 1, r["metric"])
        else:
            check(not r["estimate"], "Undefined paired comparison")
    selection = rows(FINAL / "selection.csv")
    for m in (*ARMS[1:], "verified_natural", "fixed", "strict"):
        pair = [r for r in selection if r["group"] == "all" and r["reference"] == m]
        check(sum(int(r["inputs"]) for r in pair) == 200, m)
        for side, method in (("adaptive", "adaptive"), ("reference", m)):
            for metric, key in (("pass", "joint"), ("unsupported", "unsupported"), ("explanation", "joint_useful")):
                value = sum(int(r[side + "_" + metric]) for r in pair)
                check(value == int(totals["all", method][key]), (m, side, metric))


if __name__ == "__main__":
    check_studies()
    check_opening()
    print("Public evidence checks passed, including all five matched strategies and 280 paired estimates.")
