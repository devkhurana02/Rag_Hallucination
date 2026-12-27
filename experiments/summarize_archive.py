"""Reduce a completed research workspace to aggregate, text-free figure inputs."""

import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)


def export(root):
    def get(p):
        return json.loads((root / p).read_text())

    def rows(p):
        return [json.loads(x) for x in (root / p).read_text().splitlines()]

    test = get("test_metrics.json")
    preds = rows("test_predictions.jsonl")
    y, s = map(np.array, zip(*[(r["target"], r["score"]) for r in preds]))
    assert len(s) == 900 and np.isclose(roc_auc_score(y, s), test["response"]["auroc"])
    fpr, tpr, _ = roc_curve(y, s)
    precision, recall, _ = precision_recall_curve(y, s)
    shift = get("shift_final/metrics.json")
    confirm = get("confirm400/evaluation/results.json")
    models = confirm["metrics"]
    obs = get("confirm400/evaluation/responses.json")
    assert len(obs) == 399
    bins = {}
    for name in models:
        p = np.array([r["predictions"][name]["probability"] for r in obs])
        z = np.array([r["label"] == "Unsupported" for r in obs])
        assert np.isclose(np.mean((z - p) ** 2), models[name]["all"]["brier"])
        group = np.minimum(9, (10 * p).astype(int))
        bins[name] = [
            dict(
                n=int(sum(group == i)),
                positive=int(z[group == i].sum()),
                total=float(p[group == i].sum()),
            )
            for i in range(10)
        ]
    return dict(
        benchmark=test,
        intervals=get("intervals.json"),
        roc=[fpr.tolist(), tpr.tolist()],
        pr=[recall.tolist(), precision.tolist()],
        ap=average_precision_score(y, s),
        shift={
            k: {s: shift[k][s] for s in ("raw", "calibrated")}
            for k in ("original", "qwen")
        },
        shift_intervals=shift["intervals"],
        shift_character=shift["raw_character"],
        risk=shift["qwen"]["curves"],
        primary=confirm["primary"],
        bins=bins,
        models={k: v["all"] for k, v in models.items()},
        groups={
            k: v["policies"]["global"]["15"] for k, v in models["combined"].items()
        },
        secondary=get("confirm400/evaluation/intervals.json"),
    )


if __name__ == "__main__":
    path = Path(sys.argv[2])
    with path.open("x") as f:
        json.dump(export(Path(sys.argv[1])), f, allow_nan=False, indent=2)
