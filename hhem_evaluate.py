"""Retrospective HHEM comparison. Run 'fit' before 'evaluate' in the archive."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from collections import Counter
import calibration400 as cal
import evaluate_shift as shift
from hhem_predict import OUT, LOCK, load, save, check, digest
from hhem_cohorts import (
    DEV,
    TEST,
    SHIFT,
    DETECTORS,
    original,
    predictions,
    controlled,
    shift_rows,
    originals,
    detector_rows,
    require,
)
from hhem_stats import (
    summary,
    stats,
    paired_intervals,
    paired_brier,
    distribution,
    contrast,
    at_coverage,
)

FIT = OUT / "development"
EVAL = OUT / "evaluation"


def normal(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def freeze():
    """Use only development targets for fitting and choosing cutoffs."""
    if FIT.exists():
        raise FileExistsError(FIT)
    original()
    hh = predictions()
    require(
        load(OUT / "run.json")["source"]
        == digest(Path(__file__).with_name("hhem_predict.py")),
        "Prediction code changed",
    )
    train = shift_rows(hh, "calibration")
    dev = controlled(hh, "calibration400")
    with TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        for det in DETECTORS:
            rows = detector_rows(dev, det)
            estimates, models, trace = cal.evaluate(rows)
            sensitivity = {
                b: shift.fit(detector_rows(train, det), b / 100) for b in cal.BUDGETS
            }
            if det == "lettuce":
                for name, value in [
                    ("models", models),
                    ("metrics", estimates),
                    ("folds", trace),
                ]:
                    require(
                        normal(value) == load(DEV / (name + ".json")),
                        "Development replay: " + name,
                    )
                reference = load("reports/exploratory/sensitivity.json")["budgets"]
                for b, policy in sensitivity.items():
                    require(policy == reference[str(b)]["policy"], "Qwen fit mismatch")
            for name, value in [
                ("models", models),
                ("metrics", estimates),
                ("folds", trace),
                ("oof", rows),
                ("shift", sensitivity),
            ]:
                save(root / f"{det}_{name}.json", value)
        sources = [
            Path(__file__).relative_to(Path.cwd()).with_name(n + ".py")
            for n in [
                "hhem_predict",
                "hhem_cohorts",
                "calibration400",
                "evaluate_shift",
            ]
        ]
        save(
            root / "lock.json",
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                hashes={
                    str(f): digest(f)
                    for f in [LOCK, OUT / "original_hashes.json", *sources]
                },
                artifacts={p.name: digest(p) for p in root.glob("*.json")},
            ),
        )
        root.rename(FIT)
    print("Saved development fits and thresholds. LettuceDetect replay verified.")


def integrity():
    original()
    lock = load(FIT / "lock.json")
    check(lock["hashes"])
    check({FIT / k: v for k, v in lock["artifacts"].items()})
    return predictions()


def groups(rows):
    groups = {"all": np.ones(len(rows), bool)}
    for keys in [("model",), ("style",), ("model", "style")]:
        values = np.array([" ".join(r[k] for k in keys) for r in rows])
        groups.update({k: values == k for k in sorted(set(values))})
    bands = np.array(
        [r["model"] + (" <=25" if r["words"] <= 25 else " >25") for r in rows]
    )
    groups.update({k: bands == k for k in cal.BANDS if (bands == k).any()})
    return groups, bands


def apply(rows, models):
    """Use the original design matrix, decisions and empirical pass rules."""
    x = cal.design(rows)
    y = np.array([r["target"] for r in rows], bool)
    masks, bands = groups(rows)
    metrics, probs = {}, {}
    for name, cols in cal.FEATURES.items():
        model = models[name]
        require(model["features"] == [cal.NAMES[i] for i in cols], "Feature mismatch")
        p = cal.predict(model["fit"], x[:, cols])
        probs[name] = p
        decisions = {}
        for kind, table in model["rules"].items():
            rules = {k: {int(b): r for b, r in v.items()} for k, v in table.items()}
            decisions[kind] = {b: cal.decide(p, bands, rules, b) for b in cal.BUDGETS}
        metrics[name] = {
            g: cal.summarize(
                y[m],
                p[m],
                {k: {b: d[m] for b, d in v.items()} for k, v in decisions.items()},
            )
            for g, m in masks.items()
        }
        for i, row in enumerate(rows):
            row.setdefault("predictions", {})[name] = dict(
                probability=float(p[i]),
                decisions={
                    kind: {b: int(d[i]) for b, d in v.items()}
                    for kind, v in decisions.items()
                },
            )
    return metrics, probs


def transfer(cohorts, det, folder):
    policies = load(FIT / f"{det}_shift.json")
    prior = load("reports/exploratory/sensitivity.json")["budgets"]
    ref = load(SHIFT / "metrics.json")
    outputs = {}
    for stage in ["shift", "matched", "verbosity"]:
        rows = detector_rows(cohorts[stage], det)
        gold = np.array([r["target"] for r in rows])
        result = {}
        for b, policy in policies.items():
            metrics, p, d = shift.evaluate(rows, policy)
            details = metrics["selective"]
            details["unsupported_releases"] = int(
                ((d == "Supported") & (gold == 1)).sum()
            )
            details["released"] = int((d == "Supported").sum())
            details["release_error"] = (
                details["unsupported_releases"] / details["released"]
                if details["released"]
                else None
            )
            details["raw_misses"] = dict(
                Counter(
                    d[
                        (gold == 1) & (np.array([r["predicted"] for r in rows]) == 0)
                    ].tolist()
                )
            )
            if det == "lettuce" and stage != "verbosity":
                arm = "qwen" if stage == "shift" else "original"
                check_policy = prior[b][arm]
                require(
                    all(
                        details[k] == check_policy[k]
                        for k in (
                            "threshold",
                            "accepted",
                            "coverage",
                            "risk",
                            "errors",
                            "decisions",
                        )
                    ),
                    "Original policy replay",
                )
                for k in ("raw", "calibrated"):
                    require(metrics[k] == ref[arm][k], "Original metrics replay")
            result[b] = details
            for r, prob, decision in zip(rows, p, d):
                r["probability"] = float(prob)
                r.setdefault("decisions", {})[b] = str(decision)
        outputs[stage] = dict(calibrated=metrics["calibrated"], policies=result)
        save(folder / f"{det}_{stage}.json", rows)
    return outputs


def evaluate():
    if EVAL.exists():
        raise FileExistsError(EVAL)
    hh = integrity()
    qwen = shift_rows(hh, "evaluation")
    benchmark, matched = originals(hh, qwen)
    prior = shift_rows(hh, "calibration")
    require(
        not {r["cluster"] for r in prior} & {r["cluster"] for r in benchmark},
        "Overlapping sources",
    )
    arms = {s: controlled(hh, s) for s in ("verbosity", "calibration400", "confirm400")}
    test = arms["confirm400"]
    require(
        not {r["article"] for r in test}
        & {r["article"] for s in ("calibration400", "verbosity") for r in arms[s]},
        "Overlapping articles",
    )
    cohorts = dict(benchmark=benchmark, matched=matched, shift=qwen, **arms)
    totals = {s: summary(rows) for s, rows in cohorts.items()}
    bygroup = {
        s: {
            k: summary([r for r, m in zip(rows, mask) if m])
            for k, mask in groups(rows)[0].items()
        }
        for s, rows in arms.items()
    }
    ref = load("reports/test_metrics.json")["response"]
    require(
        all(totals["benchmark"]["lettuce"][k] == v for k, v in ref.items()),
        "Baseline mismatch",
    )
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        save(folder / "cohorts.json", cohorts)
        save(folder / "raw_metrics.json", totals)
        save(folder / "subgroups.json", bygroup)
        save(folder / "paired.json", paired_intervals(cohorts))
        save(
            folder / "shift_transfer.json",
            {det: transfer(cohorts, det, folder) for det in DETECTORS},
        )
        contrasts, curves, passing, full, probs = {}, {}, {}, {}, {}
        for det in DETECTORS:
            rows = detector_rows(test, det)
            metrics, p = apply(rows, load(FIT / f"{det}_models.json"))
            probs[det] = p
            if det == "lettuce":
                ref = load(TEST / "results.json")
                require(
                    normal(metrics) == ref["metrics"], "Confirmation replay mismatch"
                )
                require(
                    [normal(r["predictions"]) for r in rows]
                    == [r["predictions"] for r in load(TEST / "responses.json")],
                    "Decision mismatch",
                )
            save(folder / f"{det}_confirmation.json", rows)
            save(folder / f"{det}_metrics.json", metrics)
            passing[det] = {}
            curves[det] = {}
            full[det] = {}
            y = np.array([r["target"] for r in rows])
            for name, model in metrics.items():
                full[det][name] = stats(y, p[name], p[name] >= 0.5)
                curves[det][name] = {
                    str(rate): at_coverage(rows, p[name], rate)
                    for rate in (0.50, 0.75, 0.90, 1.0)
                }
                if name != "combined":
                    contrasts[f"{det}_combined_minus_{name}"] = paired_brier(
                        rows, p["combined"], p[name]
                    )
                for kind, table in model["all"]["policies"].items():
                    for b, overall in table.items():
                        success = [
                            k
                            for k in cal.BANDS
                            if model[k]["policies"][kind][b][
                                "meets_empirical_constraints"
                            ]
                        ]
                        passing[det][f"{name}/{kind}/{b}"] = dict(
                            overall=overall["meets_empirical_constraints"],
                            passed=success,
                        )
        for name in cal.FEATURES:
            contrasts[f"hhem_minus_lettuce_{name}"] = contrast(
                *[distribution(test, d, probs[d][name]) for d in ["hhem", "lettuce"]]
            )
        save(
            folder / "calibrated.json",
            dict(
                summary=full,
                contrasts=contrasts,
                passing=passing,
                matched_coverage=curves,
            ),
        )
        save(
            folder / "checksums.json",
            dict(
                files={p.name: digest(p) for p in folder.glob("*.json")},
                sources={
                    str(p.relative_to(Path.cwd()) if p.is_absolute() else p): digest(p)
                    for p in (
                        Path(__file__),
                        Path(__file__).with_name("hhem_stats.py"),
                        FIT / "lock.json",
                    )
                },
            ),
        )
        original()
        folder.rename(EVAL)
    print(
        "Original decisions and metrics reproduced exactly. Paired results saved to",
        EVAL,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "evaluate"])
    args = parser.parse_args()
    (freeze if args.phase == "fit" else evaluate)()
