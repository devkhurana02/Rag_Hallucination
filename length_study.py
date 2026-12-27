"""Exploratory response length controls. Never changes the paper's frozen outputs."""

import json
import sys
from math import ceil, comb
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from collect_tokens import CACHE, OUT
from evaluate_shift import INPUT, BASE, read, check, labeled, digest, save


def guard():
    for line in (OUT / "prior.sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        if digest(Path(p)) != h:
            raise ValueError(p)


def expected_max(probs, k):
    """Mean sample maximum over all size-k subsets of token positions."""
    p = np.sort(probs)
    n = len(p)
    if not 1 <= k <= n:
        raise ValueError(k)
    return sum(p[i] * (comb(i, k - 1) / comb(n, k)) for i in range(k - 1, n))


def pool(values):
    p = np.sort(np.asarray(values, dtype=float))
    if not len(p) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Empty or invalid probabilities")
    return dict(
        maximum=float(p[-1]),
        mean=float(p.mean()),
        top3=float(p[-3:].mean()),
        top10pct=float(p[-ceil(len(p) * 0.1) :].mean()),
        density=float((p > 0.5).mean()),
    )


def record(row, answer, probs):
    scores = pool(probs)
    if (
        abs(scores["maximum"] - row["score"]) > 1e-4
        or int(scores["maximum"] > 0.5) != row["predicted"]
    ):
        raise ValueError(
            ("Prediction drift", row["source_id"], scores["maximum"], row["score"])
        )
    return dict(
        source=row["source_id"],
        target=row["target"],
        words=len(answer.split()),
        tokens=len(probs),
        scores=scores,
        probs=probs,
        model=row["model"],
        difference=abs(scores["maximum"] - row["score"]),
    )


def load_data(labels, q_only=False):
    guard()
    prov = json.loads(Path("reports/shift_final/provenance.json").read_text())
    if digest(labels) != prov["grounding-review-completed.json"]:
        raise ValueError("Review hash")
    annotations, orig, _ = check(labels)
    answers = {r["source_id"]: r["response"] for r in read(INPUT)}

    def group(role):
        return [
            record(
                r,
                answers[r["source_id"]],
                [t["prob"] for t, (a, b) in zip(r["tokens"], r["offsets"]) if b > a],
            )
            for r in labeled(role, annotations)[0]
        ]

    train, q = group("calibration"), group("evaluation")
    assert len(train) == 88 and len(q) == 136
    if q_only:
        return train, q, []
    tokens = {r["id"]: r for r in read(CACHE)}
    texts = {r["id"]: r["response"] for r in read(Path("data/test.jsonl"))}
    baseline = []
    for item in q:
        for r in orig[item["source"]]:
            raw = tokens[r["id"]]
            assert raw["source_id"] == item["source"]
            baseline.append(record(r, texts[r["id"]], raw["probs"]))
    assert len(baseline) == len(tokens) == 816
    return train, q, baseline


def values(rows, name):
    return np.array([r["scores"][name] for r in rows])


def target(rows):
    return np.array([r["target"] for r in rows])


def features(rows, method):
    scores = values(rows, "maximum" if method == "max_length" else method)
    x = logit(np.clip(scores, 1e-6, 1 - 1e-6))
    if method == "max_length":
        return np.column_stack((x, np.log([r["tokens"] for r in rows])))
    return x[:, None]


def measures(y, x):
    pred = x >= 0.5
    pos = y == 1
    return dict(
        auc=roc_auc_score(y, x) if len(set(y)) == 2 else None,
        ap=average_precision_score(y, x) if pos.any() else None,
        f1=f1_score(y, pred, zero_division=0),
        tp=int(pred[pos].sum()),
        fp=int(pred[~pos].sum()),
    )


def calibrations(train, q, o):
    results = {}
    for method in [*q[0]["scores"], "max_length"]:
        model = LogisticRegression().fit(features(train, method), target(train))
        entry = dict(coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
        for name, rows in [("qwen", q), ("original", o)]:
            if not rows:
                continue
            p = model.predict_proba(features(rows, method))[:, 1]
            y = target(rows)
            if method == "max_length":
                for row, score in zip(rows, p):
                    row["scores"][method] = float(score)
            entry[name] = dict(**measures(y, p), brier=float(np.mean((y - p) ** 2)))
        results[method] = entry
    return results


def pair_auc(rows, score, condition):
    y = target(rows)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    a = score[pos, None]
    b = score[None, neg]
    mask = condition[np.ix_(pos, neg)]
    return dict(
        pairs=int(mask.sum()),
        positive_cases=int(mask.any(axis=1).sum()),
        negative_cases=int(mask.any(axis=0).sum()),
        auc=float(((a > b) + 0.5 * (a == b))[mask].mean()) if mask.any() else None,
    )


def within(rows):
    w = np.array([r["words"] for r in rows])
    t = np.array([r["tokens"] for r in rows])
    results = {}
    for name, a, ratio in [
        ("exact_words", w, 1),
        ("words_125", w, 1.25),
        ("tokens_125", t, 1.25),
    ]:
        lo = np.minimum.outer(a, a)
        hi = np.maximum.outer(a, a)
        mask = hi <= ratio * lo
        results[name] = {
            m: pair_auc(rows, values(rows, m), mask) for m in rows[0]["scores"]
        }
    return results


def alignment(q, o):
    result = {}
    for field in ("words", "tokens"):
        for ratio in [1, 1.25, 1.5, 2]:
            matches = []
            for i, r in enumerate(q):
                for v in o[6 * i : 6 * i + 6]:
                    assert v["source"] == r["source"]
                    if max(v[field], r[field]) <= ratio * min(v[field], r[field]):
                        matches.append((i, v))
            ids = set(i for i, v in matches)
            result[f"{field}_{ratio}"] = dict(
                pairs=len(matches),
                sources=len(ids),
                original_positives=sum(v["target"] for _, v in matches),
                qwen_positives=sum(q[i]["target"] for i in ids),
            )
    return result


def fixed_budget(q, o):
    result = {}
    for k in [4, 8, 16, 32]:
        # Keep all six matched responses or drop the complete source.
        ids = [
            i
            for i, r in enumerate(q)
            if min(x["tokens"] for x in [r, *o[i * 6 : i * 6 + 6]]) >= k
        ]
        out = dict(sources=len(ids))
        for name, rows in [
            ("qwen", [q[i] for i in ids]),
            ("original", [v for i in ids for v in o[6 * i : 6 * i + 6]]),
        ]:
            if not rows:
                continue
            y = target(rows)
            mx = values(rows, "maximum")
            sampled = np.array([expected_max(r["probs"], k) for r in rows])

            def auc(x):
                return roc_auc_score(y, x) if len(set(y)) == 2 else None

            out[name] = dict(
                n=len(rows),
                positives=int(y.sum()),
                full_auc=auc(mx),
                fixed_auc=auc(sampled),
            )
        result[k] = out
    return result


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return dict(
        valid=len(valid),
        ci=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
    )


def bootstrap(q, o, train):
    # Shared source weights for both generators. Each positive-negative pair
    # receives the product of the two source draw counts.
    n = len(q)
    w = (
        np.random.default_rng(42)
        .multinomial(n, np.ones(n) / n, size=2000)
        .astype(float)
    )

    def auc(rows, mask, m):
        y = target(rows).astype(bool)
        s = values(rows, m)
        left = s[y, None]
        right = s[None, ~y]
        pairs = mask[np.ix_(y, ~y)]
        wins = ((left > right) + 0.5 * (left == right)) * pairs

        def draws(arr):
            full = np.zeros(mask.shape)
            full[np.ix_(y, ~y)] = arr
            grouped = full.reshape(n, -1, n, len(y) // n).sum(axis=(1, 3))
            return np.sum((w @ grouped) * w, axis=1)

        with np.errstate(invalid="ignore", divide="ignore"):
            return draws(wins) / draws(pairs)

    out = {}
    for mode in ["all", "matched_words", "matched_tokens", "exact_words"]:
        estimates = {}
        for name, rows in [("qwen", q), ("original", o)]:
            lengths = np.array(
                [r["tokens" if mode == "matched_tokens" else "words"] for r in rows]
            )
            mask = (
                np.ones((len(rows), len(rows)), dtype=bool)
                if mode == "all"
                else np.maximum.outer(lengths, lengths)
                <= (1 if mode == "exact_words" else 1.25)
                * np.minimum.outer(lengths, lengths)
            )
            estimates[name] = {m: auc(rows, mask, m) for m in rows[0]["scores"]}
        out[mode] = {
            m: dict(
                qwen=interval(x),
                original=interval(estimates["original"][m]),
                qwen_minus_original=interval(x - estimates["original"][m]),
                qwen_minus_max=interval(x - estimates["qwen"]["maximum"]),
            )
            for m, x in estimates["qwen"].items()
        }
    # Paired Qwen F1 contrasts holding the fitted calibration functions fixed.
    y = target(q)
    f = {}
    for m in q[0]["scores"]:
        reg = LogisticRegression().fit(features(train, m), target(train))
        pred = reg.predict(features(q, m))
        f[m] = (2 * (w @ (y * pred))) / np.maximum(1, w @ (y + pred))
    out["calibrated_f1_difference"] = {
        m: interval(x - f["maximum"]) for m, x in f.items()
    }
    return out


def probe(q):
    data = {r["source_id"]: r for r in read(OUT / "quote_probe.jsonl")}
    assert len(data) == len(q)
    y = target(q)
    full = np.array([max(data[r["source"]]["probs"]) for r in q])
    prefix = np.array([max(data[r["source"]]["prefix"]) for r in q])
    old = values(q, "maximum")
    assert all(len(data[r["source"]]["prefix"]) == r["tokens"] for r in q)
    result = {}
    for name, s in [("native", old), ("prefix", prefix), ("full", full)]:
        result[name] = dict(
            **measures(y, s),
            new_flags=int(((s > 0.5) & (old <= 0.5)).sum()),
            lost_flags=int(((s <= 0.5) & (old > 0.5)).sum()),
            median=float(np.median(s)),
        )
    w = np.random.default_rng(42).multinomial(
        len(y), np.ones(len(y)) / len(y), size=2000
    )

    def draws(z):
        a = z[y == 1, None]
        b = z[None, y == 0]
        pos = w[:, y == 1]
        neg = w[:, y == 0]
        return ((pos @ ((a > b) + 0.5 * (a == b))) * neg).sum(axis=1) / (
            pos.sum(axis=1) * neg.sum(axis=1)
        )

    result["full_minus_native"] = interval(draws(full) - draws(old))
    result["prefix_minus_native"] = interval(draws(prefix) - draws(old))
    result["suffix_only_flags"] = int(((full > 0.5) & (prefix <= 0.5)).sum())
    result["suffix_higher"] = int((full > prefix).sum())
    result["full_auc"] = {
        m: roc_auc_score(y, [pool(data[r["source"]]["probs"])[m] for r in q])
        for m in pool([1])
    }
    return result


def main():
    train, q, o = load_data(Path(sys.argv[1]))
    calibration = calibrations(train, q, o)
    metrics = dict(
        calibration=calibration,
        alignment=alignment(q, o),
        fixed=fixed_budget(q, o),
        probe=probe(q),
        max_score_drift=max(r["difference"] for r in o),
    )
    for name, rows in [("qwen", q), ("original", o)]:
        metrics[name] = dict(
            within=within(rows),
            scores={
                m: measures(target(rows), values(rows, m)) for m in rows[0]["scores"]
            },
            tokens_median=float(np.median([r["tokens"] for r in rows])),
            zero_density=int((values(rows, "density") == 0).sum()),
        )
    metrics["bootstrap"] = bootstrap(q, o, train)
    guard()
    save(OUT / "results.json", metrics)
    save(
        OUT / "scores.json",
        [{k: v for k, v in r.items() if k != "probs"} for r in q + o],
    )


if __name__ == "__main__":
    main()
