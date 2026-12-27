"""Apply locked rules only after a complete independent resolution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from calibration400 import design, predict, decide, summarize, FEATURES, NAMES, BUDGETS
from confirm400 import OUT, ROOT, LOCK, load, write, checksum
from confirm_adjudicate import reconcile
from confirm_predict import frozen, FREEZE


def evaluate(rows):
    models = load(LOCK / "models.json")
    x = design(rows)
    y = np.array([r["label"] == "Unsupported" for r in rows])
    bands = np.array(
        [r["model"] + (" <=25" if r["words"] <= 25 else " >25") for r in rows]
    )
    groups = {"all": np.ones(len(rows), bool)}
    for fields in [("model",), ("style",), ("model", "style")]:
        v = np.array([" ".join(r[k] for k in fields) for r in rows])
        groups.update({name: v == name for name in sorted(set(v))})
    groups.update({name: bands == name for name in sorted(set(bands))})
    metrics, loss = {}, {}
    for name, cols in FEATURES.items():
        m = models[name]
        assert m["features"] == [NAMES[i] for i in cols]
        p = predict(m["fit"], x[:, cols])
        loss[name] = (p - y) ** 2
        decisions = {}
        for kind, table in m["rules"].items():
            rules = {
                k: {int(b): v for b, v in cuts.items()} for k, cuts in table.items()
            }
            decisions[kind] = {b: decide(p, bands, rules, b) for b in BUDGETS}
        metrics[name] = {
            g: summarize(
                y[mask],
                p[mask],
                {k: {b: d[mask] for b, d in t.items()} for k, t in decisions.items()},
            )
            for g, mask in groups.items()
        }
        for i, row in enumerate(rows):
            row.setdefault("predictions", {})[name] = dict(
                probability=float(p[i]),
                decisions={
                    k: {b: int(d[i]) for b, d in t.items()}
                    for k, t in decisions.items()
                },
            )
    delta = loss["combined"] - loss["score"]
    articles, idx = np.unique([r["article"] for r in rows], return_inverse=True)
    n = len(articles)
    w = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=5000)
    boot = (w @ np.bincount(idx, weights=delta)) / (w @ np.bincount(idx))
    return dict(
        metrics=metrics,
        primary=dict(
            articles=n,
            combined_minus_score_brier=float(delta.mean()),
            ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
        ),
    )


def run(resolution):
    dest = OUT / "evaluation"
    if dest.exists():
        raise FileExistsError(dest)
    paths = [OUT / f"confirm400-{s}.json" for s in "AB"]
    labels, stats, pending = reconcile(paths, resolution)
    if pending or len(labels) != 400:
        raise ValueError("Incomplete resolution")
    predictions = frozen()
    articles = {r["id"]: r["article"] for r in load(ROOT / "sources.json")}
    rows, refusals = [], []
    for r in load(ROOT / "responses.json"):
        key = r["id"], r["model"], r["style"]
        item = dict(
            id=key[0],
            model=key[1],
            style=key[2],
            words=len(r["response"].split()),
            article=articles[key[0]],
            label=labels[key]["label"],
            score=predictions[key]["score"],
        )
        (refusals if item["label"] == "Refusal" else rows).append(item)
    results = evaluate(rows)
    files = [
        *paths,
        resolution,
        FREEZE,
        LOCK / "models.json",
        Path(__file__),
        Path("confirm_adjudicate.py"),
    ]
    with TemporaryDirectory(dir=OUT) as temp:
        for name, obj in [
            ("results", results),
            ("responses", rows),
            ("refusals", refusals),
            ("agreement", stats),
            ("provenance", {str(p): checksum(p) for p in files}),
        ]:
            write(Path(temp) / (name + ".json"), obj)
        Path(temp).rename(dest)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
