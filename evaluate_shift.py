"""Validate by default. Use --final only after human adjudication."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from benchmark import REV, MODEL
from metrics import chars, counts
from predict_shift import INPUT, OUTPUT, META, digest, read, verify
from validate_review import validate

BASE = Path("reports/test_predictions.jsonl")
GRID = np.arange(50, 101) / 100
SEED = 42


def check(labels):
    review = json.loads(labels.read_text())
    totals = validate(review, INPUT)
    if totals["Pending"] or totals["Unsure"]:
        raise ValueError("Resolve pending and unsure verdicts before evaluation")
    audit = verify(OUTPUT)
    metadata = json.loads(META.read_text())
    if any(metadata[k] != v for k, v in audit.items()) or (
        metadata["detector"],
        metadata["revision"],
    ) != (MODEL, REV):
        raise ValueError("Shift prediction provenance mismatch")
    manifest = json.loads(Path("reports/shift_manifest.json").read_text())
    expected = {"calibration": "train", "evaluation": "test"}
    if audit["roles"] != {"calibration": 100, "evaluation": 150} or any(
        expected.get(m["role"]) != m["split"] for m in manifest
    ):
        raise ValueError("Invalid split")
    answers = {r["source_id"]: r for r in read(INPUT)}
    original = defaultdict(list)
    baseline = json.loads(Path("reports/test_metrics.json").read_text())
    if (baseline["checkpoint"], baseline["revision"]) != (MODEL, REV):
        raise ValueError("Baseline checkpoint mismatch")
    for p, r in zip(read(BASE), read(Path("data/test.jsonl")), strict=True):
        key = p["source_id"]
        if (
            any(p[k] != r[k] for k in ("source_id", "model", "id", "target"))
            or any(answers[key][k] != r[k] for k in ("question", "context"))
            or not 0 <= p["score"] <= 1
        ):
            raise ValueError("Baseline alignment mismatch")
        original[key].append(p)
    if set(original) != {
        m["source_id"] for m in manifest if m["role"] == "evaluation"
    } or any(
        len(group) != 6 or {p["model"] for p in group} != set(baseline["generators"])
        for group in original.values()
    ):
        raise ValueError("Unmatched baseline groups")
    annotations = {r["source_id"]: r for r in review["records"]}
    return annotations, original, totals


def labeled(role, annotations):
    rows, refusals = [], []
    for p in read(OUTPUT):
        if p["role"] != role:
            continue
        r = annotations[p["source_id"]]
        if r["label"] == "Refusal":
            refusals.append(p["source_id"])
        else:
            rows.append(
                dict(p, target=int(r["label"] == "Unsupported"), gold=r["spans"])
            )
    return rows, refusals


def arrays(rows):
    return tuple(
        np.array([r[k] for r in rows]) for k in ("target", "score", "predicted")
    )


def feature(scores):
    return logit(np.clip(scores, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def selection(y, prob, threshold):
    accepted = np.maximum(prob, 1 - prob) >= threshold
    errors = (prob >= 0.5) != y
    return dict(
        threshold=float(threshold),
        coverage=float(accepted.mean()),
        risk=float(errors[accepted].mean()) if accepted.any() else None,
        accepted=int(accepted.sum()),
        errors=int(errors[accepted].sum()),
    )


def choose(y, prob, budget):
    for threshold in GRID:
        stats = selection(y, prob, threshold)
        if stats["accepted"] >= 10 and stats["risk"] <= budget:
            return stats
    return dict(selection(y, prob, 1.01), threshold=None)


def fit(rows, budget):
    y, scores, _ = arrays(rows)
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated calibration source")
    folds = min(5, int(np.bincount(y.astype(int), minlength=2).min()))
    if folds < 2:
        raise ValueError("Need at least two calibration examples of each class")
    x = feature(scores)
    oof = np.empty(len(rows))
    for train, valid in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(
        x, y
    ):
        model = LogisticRegression().fit(x[train], y[train])
        oof[valid] = model.predict_proba(x[valid])[:, 1]
    chosen = choose(y, oof, budget)
    model = LogisticRegression().fit(x, y)
    return dict(
        slope=float(model.coef_[0, 0]),
        intercept=float(model.intercept_[0]),
        feature="logit(clip(raw_score, 1e-6, 1-1e-6))",
        folds=folds,
        n=len(rows),
        positives=int(y.sum()),
        budget=budget,
        oof_policy=chosen,
        lower=round(1 - chosen["threshold"], 8) if chosen["accepted"] else None,
        upper=chosen["threshold"] if chosen["accepted"] else None,
        abstain_all=chosen["accepted"] == 0,
    )


def calibrate(policy, scores):
    return expit(policy["intercept"] + policy["slope"] * feature(scores).ravel())


def measure(y, prob, pred):
    tp = int((pred * y).sum())
    fp, fn = int(pred.sum()) - tp, int(y.sum()) - tp
    bins = np.minimum((prob * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=prob - y)).sum() / len(y)
    pos = y.astype(bool)
    n = int(pos.sum())
    auc = (
        (rankdata(prob)[pos].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        if 0 < n < len(y)
        else None
    )
    return dict(
        n=len(y),
        positives=n,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=len(y) - tp - fp - fn,
        **counts(tp, fp, fn),
        auroc=auc,
        ece=float(ece),
        brier=float(((prob - y) ** 2).mean()),
    )


def evaluate(rows, policy):
    y, raw, pred = arrays(rows)
    prob = calibrate(policy, raw)
    threshold = 1.01 if policy["abstain_all"] else policy["upper"]
    decisions = np.where(
        np.maximum(prob, 1 - prob) < threshold,
        "Abstain",
        np.where(prob >= 0.5, "Flagged", "Supported"),
    )
    selective = selection(y, prob, threshold)
    selective["decisions"] = dict(Counter(decisions.tolist()))
    return (
        dict(
            raw=measure(y, raw, pred),
            calibrated=measure(y, prob, prob >= 0.5),
            selective=selective,
            curves={
                k: [selection(y, p, t) for t in GRID]
                for k, p in [("raw", raw), ("calibrated", prob)]
            },
        ),
        prob,
        decisions,
    )


def paired_intervals(qwen, baseline, policy, repeats=2000):
    """Resample source IDs jointly, keeping all six original answers together."""
    rng = np.random.default_rng(SEED)
    q, b = arrays(qwen), arrays(baseline)
    calibrated = calibrate(policy, q[1])
    draws = defaultdict(list)
    for _ in range(repeats):
        idx = rng.integers(len(qwen), size=len(qwen))
        ids = (6 * idx[:, None] + np.arange(6)).ravel()
        new = measure(*(a[idx] for a in q))
        old = measure(*(a[ids] for a in b))
        cal = measure(q[0][idx], calibrated[idx], calibrated[idx] >= 0.5)
        for k in ("f1", "auroc", "precision", "recall"):
            if new[k] is not None and old[k] is not None:
                draws["shift_" + k].append(new[k] - old[k])
        for k in ("ece", "brier"):
            draws["calibration_" + k].append(cal[k] - new[k])
    return {
        k: dict(ci95=np.percentile(v, [2.5, 97.5]).tolist(), valid=len(v))
        for k, v in draws.items()
    }


def overlap(rows):
    tp = fp = fn = 0
    for row in rows:
        gold, found = chars(row["gold"]), chars(row["spans"])
        tp += len(gold & found)
        fp += len(found - gold)
        fn += len(gold - found)
    return counts(tp, fp, fn)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_report(folder, result):
    q = result["qwen"]
    lines = [
        "# Matched generator comparison",
        "",
        f"Qwen answered {q['raw']['n']} of 150 evaluation questions. "
        f"Excluded {len(result['evaluation_refusals'])} pure refusals and their matched original groups.",
        "",
        "| Responses | N | Precision | Recall | F1 | AUROC | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, model in [("Original six", result["original"]), ("Qwen", q)]:
        for mode in ("raw", "calibrated"):
            m = model[mode]
            values = [
                "—" if m[k] is None else f"{m[k]:.4f}"
                for k in ("precision", "recall", "f1", "auroc", "ece", "brier")
            ]
            lines.append(f"| {name} {mode} | {m['n']} | " + " | ".join(values) + " |")
    lines += ["", "## Frozen abstention policy", ""]
    for name, model in [("Original six", result["original"]), ("Qwen", q)]:
        s = model["selective"]
        risk = "undefined" if s["risk"] is None else f"{s['risk']:.1%}"
        lines.append(
            f"- {name} coverage {s['coverage']:.1%}, accepted error {risk}, "
            + ", ".join(
                f"{k} {s['decisions'].get(k,0)}"
                for k in ("Supported", "Flagged", "Abstain")
            )
        )
    lines += [
        "",
        "## Paired differences",
        "",
        "Shift subtracts original raw from Qwen raw. Calibration subtracts Qwen raw from Qwen calibrated.",
        "",
        "| Metric | Difference | 95% bootstrap interval |",
        "|---|---:|---:|",
    ]
    for key, interval in result["intervals"].items():
        lo, hi = interval["ci95"]
        kind, metric = key.split("_")
        a, b = (
            (q["raw"], result["original"]["raw"])
            if kind == "shift"
            else (q["calibrated"], q["raw"])
        )
        lines.append(
            f"| {kind} {metric} | {a[metric]-b[metric]:+.4f} | {lo:+.4f} to {hi:+.4f} |"
        )
    lines += [
        "",
        "![Qwen risk versus coverage](risk.svg)",
        "",
        "Intervals resample evaluation questions with the fitted policy held fixed. "
        "The original data retain benchmark labeling conventions. Differences may also reflect "
        "decoding, quantization, refusal behavior and human annotation practices.",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 390" width="640" height="390">',
        '<rect width="640" height="390" fill="white"/><g font-family="sans-serif" font-size="13">',
        '<text x="62" y="22">Qwen · error among accepted answers</text>',
    ]
    for i in range(6):
        x, y = 65 + i * 106, 330 - i * 56
        svg.append(
            f'<path d="M65 {y}H595" stroke="#ddd"/><text x="22" y="{y+4}">{i*20}%</text>'
            f'<text x="{x}" y="350" text-anchor="middle">{i*20}%</text>'
        )
    for k, color, x in [("raw", "#975124", 400), ("calibrated", "#056878", 465)]:
        points = {
            (65 + 530 * p["coverage"], 330 - 280 * p["risk"])
            for p in q["curves"][k]
            if p["risk"] is not None
        }
        coords = " ".join(f"{a},{b}" for a, b in sorted(points))
        svg.append(
            f'<text x="{x}" y="22" fill="{color}">{k}</text>'
            f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="2"/>'
        )
        svg.extend(
            f'<circle cx="{a}" cy="{b}" r="2" fill="{color}"/>' for a, b in points
        )
    svg.append('<text x="270" y="378">Coverage</text></g></svg>')
    (folder / "risk.svg").write_text("".join(svg))


def execute(annotations, original, folder, budget, repeats=2000):
    train, refused = labeled("calibration", annotations)
    policy = fit(train, budget)
    save(folder / "policy.json", policy)
    test, excluded = labeled("evaluation", annotations)
    if not test:
        raise ValueError("No non-refusal evaluation records")
    baseline = [p for r in test for p in original[r["source_id"]]]
    q, prob, decisions = evaluate(test, policy)
    old, _, _ = evaluate(baseline, policy)
    result = dict(
        qwen=q,
        original=old,
        raw_character=overlap(test),
        calibration_refusals=refused,
        evaluation_refusals=excluded,
        bootstrap_repeats=repeats,
        seed=SEED,
        intervals=paired_intervals(test, baseline, policy, repeats),
    )
    save(folder / "metrics.json", result)
    with (folder / "decisions.jsonl").open("w") as stream:
        for r, p, d in zip(test, prob, decisions, strict=True):
            print(
                json.dumps(
                    dict(
                        source_id=r["source_id"],
                        target=r["target"],
                        raw=r["score"],
                        calibrated=float(p),
                        decision=str(d),
                    )
                ),
                file=stream,
            )
        for key in excluded:
            print(json.dumps(dict(source_id=key, decision="Refusal")), file=stream)
    write_report(folder, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--budget", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 <= args.budget <= 1:
        parser.error("Budget must be between 0 and 1")
    annotations, original, totals = check(args.labels)
    print("Validated review and matched sources", dict(totals))
    if not args.final:
        print("Validation only. No fitting or evaluation performed.")
        return
    dest = Path("reports/shift_final")
    if dest.exists():
        parser.error(
            "Final report already exists. Archive it before an intentional rerun."
        )
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        execute(annotations, original, folder, args.budget)
        paths = [args.labels, INPUT, OUTPUT, BASE, META, Path(__file__)]
        save(folder / "provenance.json", {p.name: digest(p) for p in paths})
        folder.rename(dest)
    print(dest / "report.md")


if __name__ == "__main__":
    main()
