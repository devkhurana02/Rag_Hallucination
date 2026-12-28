"""Create aggregate tables for the report without disclosing any individual labels."""

import csv
from hhem_predict import OUT, load, check
from hhem_cohorts import DETECTORS, original, require

DEV = OUT / "development"
TEST = OUT / "evaluation"


def write(name, rows):
    with (OUT / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


def main():
    original()
    index = load(TEST / "checksums.json")
    check(index["sources"])
    check({TEST / f: h for f, h in index["files"].items()})
    raw = load(TEST / "raw_metrics.json")
    arms = load(TEST / "subgroups.json")
    rows = []
    for cohort, whole in raw.items():
        for group, metrics in {"all": whole, **arms.get(cohort, {})}.items():
            for detector in DETECTORS:
                rows.append(
                    dict(
                        cohort=cohort,
                        group=group,
                        detector=detector,
                        **metrics[detector],
                    )
                )
    write("raw.csv", rows)
    policies = []
    for stage, base in [("development", DEV), ("confirmation", TEST)]:
        for detector in DETECTORS:
            for model, groups in load(base / f"{detector}_metrics.json").items():
                for group, s in groups.items():
                    require(s["n"] > 0, "Missing subgroup")
                    for rule, budgets in s["policies"].items():
                        for budget, point in budgets.items():
                            require(
                                point["flags"] + point["released"]
                                == point["decided"]
                                == s["n"] - point["abstained"],
                                "Decision arithmetic mismatch",
                            )
                            policies.append(
                                dict(
                                    stage=stage,
                                    detector=detector,
                                    model=model,
                                    group=group,
                                    rule=rule,
                                    budget=int(budget),
                                    **{k: v for k, v in s.items() if k != "policies"},
                                    **point,
                                )
                            )
    require(len(policies) == 1664, "Expected 2 x 832 rows")
    write("policies.csv", policies)
    confidence = []

    def add(name, k, v):
        lo, hi = v["ci95"]
        confidence.append(
            dict(
                contrast=name,
                metric=k,
                difference=v["delta"],
                low=lo,
                high=hi,
                draws=v["valid"],
            )
        )

    for c, vals in load(TEST / "paired.json").items():
        for k, v in vals.items():
            add(
                (
                    c
                    if c.endswith("_shift") or c == "shift_interaction"
                    else "hhem_minus_lettuce_" + c
                ),
                k,
                v,
            )
    for c, vals in load(TEST / "calibrated.json")["contrasts"].items():
        if "delta" in vals:
            add(c, "brier", vals)
        else:
            for k, v in vals.items():
                add(c, k, v)
    write("intervals.csv", confidence)


if __name__ == "__main__":
    main()
