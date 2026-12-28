"""Exploratory paired diagnostics on already evaluated outputs. No threshold changes."""

from collections import Counter, defaultdict
import numpy as np
from hhem_predict import OUT, load, save, check
from hhem_stats import weighted_auc, weights, ci
from hhem_cohorts import original, require, DETECTORS

ROOT = OUT / "evaluation"


def within(rows, scores, w):
    """Concordance restricted to pairs with identical generator and assigned style."""
    y = np.array([r["target"] for r in rows])
    arms = np.array([r["model"] + " " + r["style"] for r in rows])
    num = np.zeros(len(w))
    den = np.zeros(len(w))
    results = {}
    for arm in sorted(set(arms)):
        m = arms == arm
        z = y[m]
        local = w[:, m]
        pairs = (local @ z) * (local @ (1 - z))
        auc = weighted_auc(z, np.array(scores)[m], local)
        results[arm] = auc
        num += np.nan_to_num(auc) * pairs
        den += pairs
    results["within"] = num / den
    return results


def difference(x):
    return ci(x[0], x[1:])


def paired(rows, left, right):
    w, ids = weights(rows)
    counts = np.vstack([np.ones((1, len(rows))), w[:, ids]])
    estimates = [within(rows, s, counts) for s in (left, right)]
    return {
        k: dict(
            lettuce=float(v[0]),
            hhem=float(estimates[1][k][0]),
            hhem_minus_lettuce=difference(estimates[1][k] - v),
        )
        for k, v in estimates[0].items()
    }


def ratio(a, b):
    return np.divide(a, b, out=np.full(len(b), np.nan), where=b > 0)


def policy_deltas(rows):
    w, ids = weights(rows["lettuce"])
    x = np.vstack([np.ones((1, len(ids))), w[:, ids]])
    metrics = {}
    for det, arm in rows.items():
        d = np.array(
            [r["predictions"]["combined"]["decisions"]["global"]["15"] for r in arm]
        )
        y = np.array([r["target"] for r in arm])
        keep = d >= 0
        rel = d == 0
        metrics[det] = dict(
            coverage=x @ keep / x.sum(1),
            release_rate=x @ rel / x.sum(1),
            risk=ratio(x @ (keep & (d != y)), x @ keep),
            release_error=ratio(x @ (rel & (y == 1)), x @ rel),
        )
    return {
        k: difference(metrics["hhem"][k] - v) for k, v in metrics["lettuce"].items()
    }


def main():
    original()
    check({ROOT / k: v for k, v in load(ROOT / "checksums.json")["files"].items()})
    pairs = {d: load(ROOT / (d + "_confirmation.json")) for d in DETECTORS}
    left, right = pairs.values()
    require(
        all(
            l["key"] == r["key"] and l["target"] == r["target"]
            for l, r in zip(left, right, strict=True)
        ),
        "Mispaired records",
    )
    result = {
        "raw": paired(left, [r["score"] for r in left], [r["score"] for r in right]),
        "combined": paired(
            left,
            *[
                [r["predictions"]["combined"]["probability"] for r in a]
                for a in [left, right]
            ]
        ),
        "global_15_hhem_minus_lettuce": policy_deltas(pairs),
    }
    cases = {
        line.split("\t")[0]: line.split("\t")[1]
        for line in open("reports/exploratory/cases.tsv")
    }
    missed = {
        r["source_id"]: r
        for r in load(ROOT / "hhem_shift.json")
        if r["target"] and r["lettuce"] <= 0.5
    }
    require(len(cases) == 25 and cases.keys() == missed.keys(), "Miss counts changed")
    counts = defaultdict(Counter)
    for k, r in missed.items():
        counts[cases[k]]["cases"] += 1
        counts[cases[k]]["hhem_raw_flags"] += r["predicted"]
        counts[cases[k]]["hhem_15_" + r["decisions"]["15"]] += 1
    result["lettuce_misses"] = counts
    save(OUT / "exploratory.json", result)


if __name__ == "__main__":
    main()
