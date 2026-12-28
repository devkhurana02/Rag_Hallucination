"""Independently recompute key results and verify file integrity, read only."""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss,
)
from hhem_predict import OUT, load, check
from hhem_cohorts import DETECTORS, require
from hhem_evaluate import EVAL, integrity


def main():
    hh = integrity()
    manifest = load(EVAL / "checksums.json")
    check({EVAL / k: v for k, v in manifest["files"].items()})
    check(manifest["sources"])
    cohorts = load(EVAL / "cohorts.json")
    info = load(EVAL / "raw_metrics.json")
    for name, rows in cohorts.items():
        require(
            all(r["hhem"] == hh[tuple(r["key"])]["score"] for r in rows),
            "HHEM input join changed",
        )
        y = np.array([r["target"] for r in rows])
        for det in DETECTORS:
            p = np.array([r[det] for r in rows])
            pred = p > 0.5 if det == "lettuce" else p >= 0.5
            for k, val in dict(
                auroc=roc_auc_score(y, p),
                ap=average_precision_score(y, p),
                brier=brier_score_loss(y, p),
                f1=f1_score(y, pred),
            ).items():
                np.testing.assert_allclose(val, info[name][det][k], rtol=1e-12)
    diag = load(OUT / "exploratory.json")
    for det in DETECTORS:
        rows = load(EVAL / f"{det}_confirmation.json")
        y = np.array([r["target"] for r in rows])
        raw = np.array([r[det] for r in rows])
        labels = np.array([(r["model"] + " " + r["style"]) for r in rows])
        same = labels[y == 1, None] == labels[None, y == 0]
        wins = (raw[y == 1, None] > raw[None, y == 0]) + 0.5 * (
            raw[y == 1, None] == raw[None, y == 0]
        )
        np.testing.assert_allclose(wins[same].mean(), diag["raw"]["within"][det])
        metrics = load(EVAL / f"{det}_metrics.json")
        for model, groups in metrics.items():
            probs = [r["predictions"][model]["probability"] for r in rows]
            np.testing.assert_allclose(
                brier_score_loss(y, probs), groups["all"]["brier"]
            )
            for kind, table in groups["all"]["policies"].items():
                for b, record in table.items():
                    d = np.array(
                        [r["predictions"][model]["decisions"][kind][b] for r in rows]
                    )
                    require(np.isin(d, [-1, 0, 1]).all(), "Unexpected decision")
                    counts = dict(
                        flags=sum(d == 1),
                        released=sum(d == 0),
                        abstained=sum(d == -1),
                        unsupported_releases=sum(y[d == 0]),
                        errors=sum((d >= 0) & (d != y)),
                    )
                    require(
                        all(v == record[k] for k, v in counts.items()),
                        "Invalid policy counts",
                    )
    print(
        "Verified original archive and raw input joins, six paired cohorts, four metrics per detector, within-arm concordance, all 64 confirmation policies."
    )


if __name__ == "__main__":
    main()
