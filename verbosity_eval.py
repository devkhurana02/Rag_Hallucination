"""Two-reviewer, paired 2x2 evaluation. No pilot fitting or threshold search."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.special import logit, expit
from verbosity_predict import (
    ARMS,
    GEN,
    META,
    MODEL,
    OUT,
    RAW,
    REV,
    ROOT,
    digest,
    inputs,
    verify,
)
from verbosity_review import compare, decode

DEST = Path("reports/verbosity/evaluation")
CAL = Path("reports/length_study/results.json")
POLICY = Path("reports/exploratory/sensitivity.json")
SEED = 42
# Column order Q short, Q detailed, M short, M detailed
CONTRASTS = {
    "Mistral minus Qwen, short": [-1, 0, 1, 0],
    "Mistral minus Qwen, detailed": [0, -1, 0, 1],
    "Detailed minus short, Qwen": [-1, 1, 0, 0],
    "Detailed minus short, Mistral": [0, 0, -1, 1],
    "Generator difference averaged over prompts": [-0.5, -0.5, 0.5, 0.5],
    "Verbosity difference averaged over models": [-0.5, 0.5, -0.5, 0.5],
    "Interaction (Mistral change minus Qwen change)": [1, -1, -1, 1],
}
assert ARMS == [
    ("qwen", "short"),
    ("qwen", "detailed"),
    ("mistral", "short"),
    ("mistral", "detailed"),
]


def load(p):
    return json.loads(p.read_text())


def save(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def integrity():
    for line in (OUT / "review.sha256").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        if digest(Path(name)) != checksum:
            raise ValueError("Review materials changed")
    meta = load(META)
    if (
        meta["detector"],
        meta["revision"],
        meta["raw_sha256"],
        meta["generation_sha256"],
    ) != (MODEL, REV, digest(RAW), digest(GEN)):
        raise ValueError("Prediction provenance mismatch")
    return verify()


def reviews(paths, rows, resolution=None):
    mapping = load(ROOT / "private_key.json")
    answers = {k: r["response"] for k, r in rows.items()}
    a, b = [
        decode(load(path), slot, mapping, answers)
        for path, slot in zip(paths, "AB", strict=True)
    ]
    if set(a) != set(answers):
        raise ValueError("Review coverage mismatch")
    stats = compare(a, b)
    pending = stats["needs_adjudication"]
    if not pending:
        if resolution:
            raise ValueError("Unexpected adjudication")
        return a, stats, None
    keys = {left: mapping["A"]["keys"][left] for left, _ in pending}
    run = "resolve-" + digest(paths[0]) + "-" + digest(paths[1])
    if not resolution:
        tasks = []
        for left, right in pending:
            k = tuple(keys[left])
            r = rows[k]
            tasks.append(
                dict(
                    source_id=left,
                    question=r["question"],
                    context=r["context"],
                    response=r["response"],
                    review_a=a[k],
                    review_b=b[k],
                    label="",
                    spans=[],
                    notes="",
                )
            )
        return None, stats, dict(run=run, records=tasks)
    resolved = decode(load(resolution), "C", {"C": dict(keys=keys, run=run)}, answers)
    if any(r["label"] == "Unsure" for r in resolved.values()):
        raise ValueError("Resolve all unsure items")
    return {**a, **resolved}, stats, None


def divide(x, y):
    return np.divide(x, y, out=np.full(np.shape(x), np.nan), where=y > 0)


def summarize(x):
    if not np.isfinite(x[0]):
        return dict(estimate=None, ci95=None, valid=0)
    v = x[1:][np.isfinite(x[1:])]
    ci = (
        np.percentile(v, [2.5, 97.5]).tolist()
        if len(v) >= 0.9 * (len(x) - 1) and len(v) > 0
        else None
    )
    return dict(estimate=float(x[0]), ci95=ci, valid=len(v))


def panel(rows, labels, predictions, keys, weights, cal, cut):
    y = np.array([int(labels[k]["label"] == "Unsupported") for k in keys])
    declined = np.array([labels[k]["label"] == "Refusal" for k in keys])
    x = np.array([predictions[k]["score"] for k in keys])
    top = []
    for k in keys:
        p = predictions[k]
        v = [t["prob"] for t, (a, b) in zip(p["tokens"], p["offsets"]) if b > a]
        top.append(np.mean(sorted(v)[-3:]))
    info = dict(n=len(keys), refusals=int(declined.sum()), positives=int(y.sum()))
    pred = np.array([predictions[k]["predicted"] for k in keys])
    n = weights.sum(axis=1)
    w = weights * (~declined)
    count = w.sum(axis=1)
    out = dict(
        words=divide(weights @ np.array([rows[k]["words"] for k in keys]), n),
        refusal_rate=divide(weights @ declined, n),
        unsupported_rate=divide(w @ y, count),
    )
    pos = w @ y
    neg = count - pos
    for name, s in [("maximum", x), ("top3", np.array(top))]:
        cfg = cal[name]
        prob = expit(
            cfg["intercept"] + cfg["coef"][0] * logit(np.clip(s, 1e-6, 1 - 1e-6))
        )
        ranks = (s[:, None] > s[None, :]) + 0.5 * (s[:, None] == s[None, :])
        wins = ((w * y) @ ranks * w * (1 - y)).sum(axis=1)
        out[name + "_auc"] = divide(wins, pos * neg)
        out[name + "_brier"] = divide(w @ ((prob - y) ** 2), count)
        if name == "maximum":
            keep = np.maximum(prob, 1 - prob) >= cut
            out["coverage_15"] = divide(w @ keep, count)
            out["risk_15"] = divide(w @ (keep * ((prob >= 0.5) != y)), w @ keep)
            release = keep & (prob < 0.5)
            out["release_rate_15"] = divide(w @ release, n)
            out["release_error_15"] = divide(w @ (release * y), w @ release)
        decisions = [(name + "_calibrated", prob >= 0.5)]
        if name == "maximum":
            decisions.append(("raw", pred))
        for label, z in decisions:
            tp = w @ (y * z)
            flags = w @ z
            out[label + "_precision"] = divide(tp, flags)
            out[label + "_recall"] = divide(tp, pos)
            out[label + "_f1"] = divide(2 * tp, pos + flags)
            info[label] = dict(
                tp=int(tp[0]),
                fp=int(flags[0] - tp[0]),
                fn=int(pos[0] - tp[0]),
                tn=int(neg[0] - flags[0] + tp[0]),
            )
    out["top3_minus_max_auc"] = out["top3_auc"] - out["maximum_auc"]
    out["top3_minus_max_f1"] = out["top3_calibrated_f1"] - out["maximum_calibrated_f1"]
    return info, out


def evaluate(rows, labels, predictions, repeats=2000):
    if set(rows) != set(labels) or set(rows) != set(predictions):
        raise ValueError("Unpaired results")
    if any(
        r["label"] not in ("Supported", "Unsupported", "Refusal")
        for r in labels.values()
    ):
        raise ValueError("Pending annotation")
    ids = sorted({k[0] for k in rows})
    complete = [
        i for i in ids if all(labels[(i, *a)]["label"] != "Refusal" for a in ARMS)
    ]
    cal = load(CAL)["calibration"]
    cut = load(POLICY)["budgets"]["15"]["policy"]["upper"]
    rng = np.random.default_rng(SEED)

    def run(ids, all_items):
        n = len(ids)
        weights = np.vstack(
            [np.ones(n), rng.multinomial(n, np.ones(n) / n, size=repeats)]
        )
        arms = {}
        stats = []
        for arm in ARMS:
            info, metrics = panel(
                rows, labels, predictions, [(i, *arm) for i in ids], weights, cal, cut
            )
            arms[" ".join(arm)] = dict(
                **info, metrics={k: summarize(v) for k, v in metrics.items()}
            )
            stats.append(metrics)
        differences = {}
        for name, coef in CONTRASTS.items():
            differences[name] = {}
            for k in stats[0]:
                if all_items and k not in ("words", "refusal_rate", "release_rate_15"):
                    continue
                v = sum(c * s[k] for c, s in zip(coef, stats) if c)
                differences[name][k] = summarize(v)
        return dict(n=n, arms=arms, contrasts=differences)

    return dict(
        seed=SEED,
        repeats=repeats,
        all_sources=run(ids, True),
        matched=run(complete, False) if complete else None,
    )


def report(results, agreement):
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"

    def show(m):
        return fmt(m["estimate"]) + (
            " [" + ", ".join(map(fmt, m["ci95"])) + "]" if m["ci95"] else ""
        )

    lines = [
        "# Generator and verbosity pilot",
        "",
        f"Independent agreement {fmt(agreement['raw_agreement'])}, kappa {fmt(agreement['kappa'])}, character overlap F1 {fmt(agreement['character_micro_f1'])}. Items requiring resolution {len(agreement['needs_adjudication'])}.",
        "",
        "All 32 sources contribute to the first table. Binary metrics exclude pure refusals within each arm.",
        "",
        "| Arm | Refusals | Unsupported | Mean words | Raw recall | Raw F1 | Max AUROC | Top-3 AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, a in results["all_sources"]["arms"].items():
        vals = [
            fmt(a["metrics"][k]["estimate"])
            for k in ("words", "raw_recall", "raw_f1", "maximum_auc", "top3_auc")
        ]
        lines.append(
            f"| {arm} | {a['refusals']} | {a['positives']} | " + " | ".join(vals) + " |"
        )
    matched = results["matched"]
    if matched:
        lines += [
            "",
            f"## Paired comparisons on {matched['n']} complete questions",
            "",
            "Each question has four substantive answers. Differences are proportions. Brackets show paired 95% source bootstrap intervals. Positive values indicate a higher metric in the first named group.",
            "",
            "| Contrast | Unsupported prevalence | Raw recall | Raw F1 | Max AUROC |",
            "|---|---:|---:|---:|---:|",
        ]
        for contrast, metrics in matched["contrasts"].items():
            lines.append(
                "| "
                + contrast
                + " | "
                + " | ".join(
                    show(metrics[k])
                    for k in ("unsupported_rate", "raw_recall", "raw_f1", "maximum_auc")
                )
                + " |"
            )
        lines += [
            "",
            "## Transfer of the earlier Qwen calibrators",
            "",
            "| Arm | Max Brier | Top-3 Brier | Top-3 minus max calibrated F1 | 15% policy coverage | 15% accepted error |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm, a in matched["arms"].items():
            lines.append(
                "| "
                + arm
                + " | "
                + " | ".join(
                    show(a["metrics"][k])
                    for k in (
                        "maximum_brier",
                        "top3_brier",
                        "top3_minus_max_f1",
                        "coverage_15",
                        "risk_15",
                    )
                )
                + " |"
            )
    else:
        lines += ["", "No complete source groups for paired detection contrasts."]
    lines += [
        "",
        "An em dash denotes an undefined estimate. Intervals are suppressed if fewer than 90% of resamples are usable. See metrics.json for denominators and valid draws. The 15% target was exploratory on different data. This pilot cannot establish guaranteed risk or separate verbosity from changed claims.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs=2, type=Path, metavar="REVIEW")
    parser.add_argument("--resolved", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    rows = inputs()
    if digest(ROOT / "private_key.json") != next(
        line.split()[0]
        for line in (OUT / "review.sha256").read_text().splitlines()
        if line.endswith("private_key.json")
    ):
        raise ValueError("Reviewer map changed")
    labels, stats, pending = reviews(args.exports, rows, args.resolved)
    print(
        "Agreement",
        stats["raw_agreement"],
        "Kappa",
        stats["kappa"],
        "Span F1",
        stats["character_micro_f1"],
    )
    if pending:
        path = ROOT / (
            "adjudicate-"
            + digest(args.exports[0])[:8]
            + "-"
            + digest(args.exports[1])[:8]
            + ".json"
        )
        if not path.exists():
            save(path, pending)
        print(len(pending["records"]), "items for independent resolution:", path)
        if args.final:
            sys.exit("Final scoring blocked pending adjudication.")
        return
    if not args.final:
        print("Reviews valid. No detector results joined.")
        return
    if DEST.exists():
        sys.exit("Preserve existing evaluation before an intentional rerun.")
    results = evaluate(rows, labels, integrity())
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        d = Path(tmp)
        save(d / "metrics.json", results)
        save(d / "agreement.json", stats)
        paths = [
            *args.exports,
            RAW,
            META,
            CAL,
            POLICY,
            GEN,
            Path(__file__),
            ROOT / "private_key.json",
        ]
        if args.resolved:
            paths.append(args.resolved)
        save(
            d / "provenance.json", [dict(file=p.name, sha256=digest(p)) for p in paths]
        )
        (d / "report.md").write_text(report(results, stats))
        d.rename(DEST)
    print(DEST / "report.md")


if __name__ == "__main__":
    main()
