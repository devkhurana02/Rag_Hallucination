"""Post-hoc descriptive audit of the frozen comparison. No policy selection."""

import json
from collections import Counter
from pathlib import Path
from statistics import median
from sklearn.metrics import roc_auc_score, f1_score
from prepare import read


def rows(path):
    return list(read(Path(path)))


def describe(items):
    y = [r["target"] for r in items]
    lengths = [len(r["response"].split()) for r in items]
    pred = [r["predicted"] for r in items]
    return dict(
        n=len(y),
        positive=sum(y),
        median_words=median(lengths),
        median_positive_words=(
            median(v for v, t in zip(lengths, y) if t) if sum(y) else None
        ),
        length_auc=roc_auc_score(y, lengths) if len(set(y)) > 1 else None,
        detector_auc=(
            roc_auc_score(y, [r["score"] for r in items]) if len(set(y)) > 1 else None
        ),
        f1=f1_score(y, pred, zero_division=0),
        tp=sum(a * b for a, b in zip(y, pred)),
    )


def audit():
    decisions = {
        d["source_id"]: d
        for d in rows("reports/shift_final/decisions.jsonl")
        if "target" in d
    }
    q = []
    for a, p in zip(
        rows("data/shift/answers.jsonl"),
        rows("reports/shift_predictions.jsonl"),
        strict=True,
    ):
        key = a["source_id"]
        assert p["source_id"] == key
        if key in decisions:
            assert decisions[key]["raw"] == p["score"]
            q.append(
                dict(
                    a,
                    **dict(
                        target=decisions[key]["target"],
                        score=p["score"],
                        predicted=p["predicted"],
                    )
                )
            )
    original = []
    for a, p in zip(
        rows("data/test.jsonl"), rows("reports/test_predictions.jsonl"), strict=True
    ):
        assert a["id"] == p["id"] and a["target"] == p["target"]
        if a["source_id"] in decisions:
            original.append({**a, **p})
    assert len(q) == 136 and len(original) == 816
    refusal = "unable to answer based on given passages"
    nonref = [
        r for r in original if not r["response"].strip().lower().startswith(refusal)
    ]
    policy = json.loads(Path("reports/shift_final/policy.json").read_text())
    constant = policy["positives"] / policy["n"]
    ordered = sorted(q, key=lambda r: abs(r["score"] - 0.5), reverse=True)
    raw_risks = {}
    for n in (95, 117, 136):
        raw_risks[n] = dict(
            errors=sum(r["target"] != r["predicted"] for r in ordered[:n]),
            boundary_tie=n < len(q)
            and abs(ordered[n - 1]["score"] - 0.5) == abs(ordered[n]["score"] - 0.5),
        )
    return dict(
        raw_at_matched_coverage=raw_risks,
        length_overlap={
            k: [
                sum(lo <= len(r["response"].split()) < hi for r in g)
                for lo, hi in [(0, 30), (30, 60), (60, 100), (100, 100000)]
            ]
            for k, g in [("original", original), ("qwen", q)]
        },
        original=describe(original),
        qwen=describe(q),
        benchmark_quality=Counter(r["quality"] for r in original),
        benchmark_without_standard_refusal_prefix=describe(nonref),
        by_generator={
            m: describe([r for r in original if r["model"] == m])
            for m in sorted({r["model"] for r in original})
        },
        qwen_constant_calibration_prevalence_brier=sum(
            (r["target"] - constant) ** 2 for r in q
        )
        / len(q),
        qwen_always_supported_errors=sum(r["target"] for r in q),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
