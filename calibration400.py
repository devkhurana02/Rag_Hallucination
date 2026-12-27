"""Blinded reconciliation followed by explicit, article-grouped development analysis."""

import argparse, json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from calibration_predict import ROOT, REPORT, LOCK, digest, validate_sources, frozen
from verbosity_review import decode, compare

BUDGETS = (10, 15, 20, 25)
FEATURES = {
    "score": [0],
    "length": [0, 1],
    "generator": [0, 2],
    "combined": [0, 1, 2, 3, 4],
}
NAMES = [
    "score_logit",
    "log_words",
    "mistral",
    "log_words_x_mistral",
    "score_logit_x_mistral",
]
GRID = np.arange(50, 101) / 100
MIN_RELEASE = 0.10
BANDS = ["qwen <=25", "qwen >25", "mistral <=25", "mistral >25"]


def load(p):
    return json.loads(p.read_text())


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)


def reconcile(paths, rows, resolution=None):
    mapping = load(ROOT / "private_key.json")
    texts = {k: v["response"] for k, v in rows.items()}
    a, b = [
        decode(load(p), slot, mapping, texts)
        for p, slot in zip(paths, "AB", strict=True)
    ]
    if set(a) != set(texts) or set(b) != set(texts):
        raise ValueError("Incomplete pairing")
    stats = compare(a, b)
    run = "resolve400-" + "-".join(map(digest, paths))
    keys = {i: mapping["A"]["keys"][i] for i, _ in stats["needs_adjudication"]}
    if not keys:
        if resolution:
            raise ValueError("Unexpected adjudication")
        return a, stats, None
    if not resolution:
        tasks = []
        for alias, identity in keys.items():
            k = tuple(identity)
            tasks.append(
                dict(
                    source_id=alias,
                    **{f: rows[k][f] for f in ("question", "context", "response")},
                    review_a=a[k],
                    review_b=b[k],
                    label="",
                    spans=[],
                    notes=""
                )
            )
        return None, stats, dict(run=run, records=tasks)
    resolved = decode(load(resolution), "C", {"C": dict(run=run, keys=keys)}, texts)
    if any(r["label"] == "Unsure" for r in resolved.values()):
        raise ValueError("Unresolved verdict")
    return {**a, **resolved}, stats, None


def design(records):
    s = logit(np.clip([r["score"] for r in records], 1e-6, 1 - 1e-6))
    l = np.log([r["words"] for r in records])
    m = np.array([r["model"] == "mistral" for r in records], int)
    return np.column_stack([s, l, m, l * m, s * m])


def fit(x, y):
    if np.unique(y).size < 2:
        raise ValueError("Need both classes in every training fold")
    model = LogisticRegression(max_iter=1000).fit(x, y)
    return dict(intercept=float(model.intercept_[0]), coef=model.coef_[0].tolist())


def predict(params, x):
    return expit(params["intercept"] + x @ params["coef"])


def folds(groups, n):
    return GroupKFold(n_splits=n).split(groups, groups=groups)


def oof(x, y, g):
    p = np.full(len(y), np.nan)
    for tr, va in folds(g, 4):
        p[va] = predict(fit(x[tr], y[tr]), x[va])
    if not np.isfinite(p).all():
        raise ValueError("Incomplete folds")
    return p


def thresholds(y, p):
    flag = p >= 0.5
    keep = np.maximum(p, 1 - p)[:, None] >= GRID
    releases = keep & ~flag[:, None]
    n = keep.sum(0)
    r = releases.sum(0)
    errors = (keep & (flag != y)[:, None]).sum(0)
    bad = (releases & y[:, None]).sum(0)
    rules = {}
    for b in BUDGETS:
        feasible = (
            (n >= 10)
            & (r >= max(5, MIN_RELEASE * len(y)))
            & (100 * errors <= b * n)
            & (100 * bad <= b * r)
        )
        valid = np.flatnonzero(feasible)
        rules[b] = None
        if len(valid):
            j = valid[0]
            rules[b] = dict(
                cut=float(GRID[j]),
                n=len(y),
                decided=int(n[j]),
                released=int(r[j]),
                errors=int(errors[j]),
                bad=int(bad[j]),
            )
    return rules


def policies(y, p, bands):
    return {
        "global": {"all": thresholds(y, p)},
        "subgroup": {k: thresholds(y[bands == k], p[bands == k]) for k in BANDS},
    }


def decide(p, bands, rules, budget):
    cuts = np.full(len(p), 2.0)
    for band, table in rules.items():
        if table[budget] is not None:
            mask = np.ones(len(p), bool) if band == "all" else bands == band
            cuts[mask] = table[budget]["cut"]
    return np.where(np.maximum(p, 1 - p) >= cuts, (p >= 0.5).astype(int), -1)


def selective(y, d, b):
    keep = d >= 0
    release = d == 0
    n, r = int(keep.sum()), int(release.sum())
    errors = int((keep & (d != y)).sum())
    bad = int((release & y).sum())
    return dict(
        decided=n,
        errors=errors,
        coverage=n / len(y),
        risk=errors / n if n else None,
        flags=n - r,
        abstained=len(y) - n,
        released=r,
        unsupported_releases=bad,
        release_rate=r / len(y),
        release_error=bad / r if r else None,
        meets_empirical_constraints=bool(
            n >= 10
            and r >= max(5, MIN_RELEASE * len(y))
            and errors * 100 <= b * n
            and bad * 100 <= b * r
        ),
    )


def summarize(y, p, decisions):
    z = p >= 0.5
    denom = int(y.sum() + z.sum())
    bins = np.minimum((p * 10).astype(int), 9)
    return dict(
        n=len(y),
        positives=int(y.sum()),
        observed=float(y.mean()),
        mean_probability=float(p.mean()),
        brier=float(np.mean((p - y) ** 2)),
        ece=float(np.abs(np.bincount(bins, weights=p - y)).sum() / len(y)),
        f1=2 * int((z & y).sum()) / denom if denom else None,
        policies={
            kind: {b: selective(y, d, b) for b, d in table.items()}
            for kind, table in decisions.items()
        },
    )


def evaluate(records):
    y = np.array([r["target"] for r in records], bool)
    g = np.array([r["article"] for r in records])
    if len(set(g)) < 5:
        raise ValueError("Insufficient non-refusal articles")
    bands = np.array(
        [r["model"] + (" <=25" if r["words"] <= 25 else " >25") for r in records]
    )
    groups = {"all": np.ones(len(y), bool)}
    for names in [("model",), ("style",), ("model", "style")]:
        values = np.array([" ".join(r[k] for k in names) for r in records])
        groups.update({v: values == v for v in sorted(set(values))})
    groups.update({k: bands == k for k in BANDS if (bands == k).any()})
    data = design(records)
    metrics, models, trace = {}, {}, {}
    for name, cols in FEATURES.items():
        x = data[:, cols]
        p = np.full(len(y), np.nan)
        d = {
            kind: {b: np.full(len(y), -1) for b in BUDGETS}
            for kind in ("global", "subgroup")
        }
        trace[name] = []
        for i, (tr, va) in enumerate(folds(g, 5)):
            params = fit(x[tr], y[tr])
            p[va] = predict(params, x[va])
            rules = policies(y[tr], oof(x[tr], y[tr], g[tr]), bands[tr])
            trace[name].append(
                dict(fold=i, held_articles=sorted(set(g[va])), fit=params, rules=rules)
            )
            for kind, table in d.items():
                for b in BUDGETS:
                    table[b][va] = decide(p[va], bands[va], rules[kind], b)
        if not np.isfinite(p).all():
            raise ValueError("Missing held-out estimates")
        metrics[name] = {
            group: summarize(
                y[m],
                p[m],
                {
                    kind: {b: v[m] for b, v in table.items()}
                    for kind, table in d.items()
                },
            )
            for group, m in groups.items()
        }
        for i, row in enumerate(records):
            row.setdefault("held_out", {})[name] = dict(
                probability=float(p[i]),
                decisions={
                    kind: {b: int(v[i]) for b, v in table.items()}
                    for kind, table in d.items()
                },
            )
        models[name] = dict(
            features=[NAMES[i] for i in cols],
            fit=fit(x, y),
            rules=policies(y, p, bands),
        )
    return metrics, models, trace


def analyze(paths, resolution=None, train=False, out=REPORT):
    rows = validate_sources()
    labels, stats, tasks = reconcile(paths, rows, resolution)
    print(
        "Agreement",
        stats["raw_agreement"],
        "Kappa",
        stats["kappa"],
        "Disputes",
        len(stats["needs_adjudication"]),
    )
    if tasks:
        path = out / (
            "adjudicate-"
            + digest(paths[0])[:12]
            + "-"
            + digest(paths[1])[:12]
            + ".json"
        )
        if not path.exists():
            save(path, tasks)
        elif load(path) != tasks:
            raise ValueError("Keep the task unchanged and resolve a copy")
        print(path)
        if train:
            raise ValueError("Adjudication required before fitting")
        return
    if not train:
        return
    dest = out / "development"
    if dest.exists():
        raise FileExistsError(dest)
    preds = frozen()
    articles = {r["id"]: r["article"] for r in load(ROOT / "sources.json")}
    records, refusals = [], []
    for key in sorted(rows):
        i, model, style = key
        row = dict(
            id=i,
            model=model,
            style=style,
            article=articles[i],
            words=len(rows[key]["response"].split()),
        )
        if labels[key]["label"] == "Refusal":
            refusals.append(row)
        else:
            records.append(
                dict(
                    **row,
                    score=preds[key]["score"],
                    target=int(labels[key]["label"] == "Unsupported")
                )
            )
    metrics, models, trace = evaluate(records)
    files = [
        *paths,
        LOCK,
        Path(__file__),
        Path("verbosity_review.py"),
        Path("calibration_predict.py"),
    ]
    if resolution:
        files.append(resolution)
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for name, obj in [
            ("metrics", metrics),
            ("models", models),
            ("folds", trace),
            ("held_out", records),
            ("refusals", refusals),
            ("agreement", stats),
            ("provenance", {str(p): digest(p) for p in files}),
        ]:
            save(folder / (name + ".json"), obj)
        folder.rename(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs=2)
    parser.add_argument("--resolved", type=Path)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    analyze(args.exports, args.resolved, args.train)
