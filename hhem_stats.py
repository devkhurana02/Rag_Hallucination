"""Paired detector metrics, resampling source clusters in both arms together."""

import numpy as np
from sklearn.metrics import average_precision_score
from evaluate_shift import measure
from hhem_cohorts import DETECTORS, require

DRAWS = 5000
SEED = 42


def stats(y, p, d):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    d = np.asarray(d, bool)
    require(
        y.shape == p.shape == d.shape
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1)),
        "Invalid inputs",
    )
    return dict(
        measure(y, p, d),
        accuracy=float(np.mean(d == y)),
        ap=float(average_precision_score(y, p)) if y.any() else None,
    )


def raw(rows, name):
    y = np.array([r["target"] for r in rows])
    p = np.array([r[name] for r in rows])
    d = p > 0.5 if name == "lettuce" else p >= 0.5
    return y, p, d


def overlap(rows):
    y, _, l = raw(rows, "lettuce")
    _, _, h = raw(rows, "hhem")
    return {
        label: {
            k: int(((y == target) & mask).sum())
            for k, mask in [
                ("both_flag", l & h),
                ("lettuce_only", l & ~h),
                ("hhem_only", ~l & h),
                ("neither", ~l & ~h),
            ]
        }
        for label, target in [("unsupported", 1), ("supported", 0)]
    }


def summary(rows):
    return dict(
        **{det: stats(*raw(rows, det)) for det in DETECTORS}, flags=overlap(rows)
    )


def ci(estimate, samples):
    valid = samples[np.isfinite(samples)]
    return dict(
        delta=float(estimate),
        ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
        valid=len(valid),
    )


def weights(rows):
    groups, ids = np.unique([r["cluster"] for r in rows], return_inverse=True)
    n = len(groups)
    w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=DRAWS)
    return w, ids


def weighted_auc(y, p, w):
    """Count weighted positive-negative comparisons including half credit for ties."""
    order = np.argsort(p, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    a = w[:, order]
    positive = np.add.reduceat(a * y[order], first, axis=1)
    negative = np.add.reduceat(a * (1 - y[order]), first, axis=1)
    wins = (positive * (negative.cumsum(axis=1) - 0.5 * negative)).sum(axis=1)
    den = positive.sum(axis=1) * negative.sum(axis=1)
    return np.divide(wins, den, out=np.full(len(w), np.nan), where=den > 0)


def distribution(rows, detector, p=None):
    y, s, d = raw(rows, detector)
    if p is not None:
        s = np.asarray(p)
        d = s >= 0.5
    w, ids = weights(rows)
    draws = {k: [] for k in ["auroc", "f1", "brier", "recall", "accuracy"]}
    for i in range(0, len(w), 250):
        a = w[i : i + 250, ids]
        tp = a @ (y * d)
        pos = a @ y
        den = pos + a @ d
        draws["f1"].append(
            np.divide(2 * tp, den, out=np.full(len(a), np.nan), where=den > 0)
        )
        draws["recall"].append(
            np.divide(tp, pos, out=np.full(len(a), np.nan), where=pos > 0)
        )
        draws["auroc"].append(weighted_auc(y, s, a))
        draws["brier"].append((a @ ((s - y) ** 2)) / a.sum(1))
        draws["accuracy"].append((a @ (d == y)) / a.sum(1))
    return stats(y, s, d), {k: np.concatenate(v) for k, v in draws.items()}


def contrast(a, b):
    return {k: ci(a[0][k] - b[0][k], a[1][k] - b[1][k]) for k in a[1]}


def paired_intervals(cohorts):
    base = {}
    result = {}
    for name, rows in cohorts.items():
        arms = {det: distribution(rows, det) for det in DETECTORS}
        base[name] = arms
        result[name] = contrast(arms["hhem"], arms["lettuce"])
    require(
        {r["cluster"] for r in cohorts["matched"]}
        == {r["cluster"] for r in cohorts["shift"]},
        "Not paired",
    )
    # Both arms index the same sorted source IDs with equal bootstrap weights.
    for det in DETECTORS:
        result[det + "_shift"] = contrast(base["shift"][det], base["matched"][det])
    result["shift_interaction"] = {}
    for k in ("auroc", "f1"):
        delta = lambda stage: base[stage]["hhem"][1][k] - base[stage]["lettuce"][1][k]
        result["shift_interaction"][k] = ci(
            result["shift"][k]["delta"] - result["matched"][k]["delta"],
            delta("shift") - delta("matched"),
        )
    return result


def paired_brier(rows, first, second):
    y = np.array([r["target"] for r in rows])
    delta = (np.asarray(first) - y) ** 2 - (np.asarray(second) - y) ** 2
    w, ids = weights(rows)
    return ci(
        delta.mean(), (w @ np.bincount(ids, weights=delta)) / (w @ np.bincount(ids))
    )


def at_coverage(rows, p, rate):
    """Descriptive only. Use the same count, with deterministic ID tie-breaking."""
    y = np.array([r["target"] for r in rows])
    p = np.asarray(p)
    n = round(rate * len(y))
    idx = sorted(
        range(len(y)), key=lambda i: (-max(p[i], 1 - p[i]), tuple(rows[i]["key"]))
    )[:n]
    d = p[idx] >= 0.5
    errors = int((d != y[idx]).sum())
    releases = int((~d).sum())
    bad = int((~d & (y[idx] == 1)).sum())
    return dict(
        decided=n,
        coverage=n / len(y),
        errors=errors,
        risk=errors / n,
        released=releases,
        unsupported_releases=bad,
        release_error=bad / releases if releases else None,
    )
