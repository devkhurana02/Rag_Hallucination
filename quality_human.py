"""After independent review, validate exports, resolve disputes, then estimate paired quality."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, json
import numpy as np

from quality_common import (
    OUT,
    REPO,
    load,
    save,
    guard,
    verify_stage,
    text_hash,
    digest,
    check,
)
from quality_compare import RESULT, MATCHED, require, csvfile
from quality_review import REVIEW, audit
from revision_review import decode, FIELDS
from revision_adjudicate import NAMES, pending, summaries, validate
from revision_human import indicators, weights, interval


def review(paths):
    guard()
    for stage in (
        "qwen",
        "mistral",
        "qwen_inference",
        "mistral_inference",
        "comparison",
        "review",
    ):
        verify_stage(stage)
    key = load(REVIEW / "private_key.json")
    items = load(RESULT / "items.json")
    audit(items, key)
    ratings = []
    notes = []
    for s, p in zip("AB", paths, strict=True):
        x = load(p)
        ratings.append(decode(x, key[s]))
        notes.append(
            {key[s]["aliases"][r["id"]]: r.get("notes", "") for r in x["records"]}
        )
        require(all(isinstance(v, str) for v in notes[-1].values()), "Malformed note")
    a, b = ratings
    require(a.keys() == b.keys() == items.keys(), "Unmatched review")
    stats = summaries(a, b)
    run = "quality-" + text_hash(json.dumps([digest(p) for p in paths]))
    todo = [h for h in a if pending(a[h], b[h])]
    todo.sort(key=lambda h: text_hash(run + h))
    cases = [
        dict(
            id=h,
            **items[h],
            review_a=a[h],
            review_b=b[h],
            pending=pending(a[h], b[h]),
            notes_a=notes[0][h],
            notes_b=notes[1][h]
        )
        for h in todo
    ]
    public = dict(
        run=run,
        names=NAMES,
        choices={k: [v for v in opts if v != "Unsure"] for k, opts in FIELDS.items()},
        items=cases,
    )
    return stats, public, ratings


def outcome(row, policy, ratings):
    h = row["decisions"][policy]
    if h is None:
        return np.zeros(8, dtype=int)
    s = indicators(ratings[h])
    return np.array(
        [
            1,
            not s["supported"],
            s["joint"],
            s["joint_useful"],
            s["complete"],
            s["coherent"],
            s["useful"],
            not row["base"],
        ],
        dtype=int,
    )


def human_metrics(ledger, ratings):
    metrics = []
    effects = []
    for group in ("all", "qwen", "mistral"):
        rr = [r for r in ledger if group == "all" or r["model"] == group]
        # Keep all answers from each source article in the same bootstrap draw.
        w = weights([{"cluster": r["article"]} for r in rr])
        draws = {}
        for name in rr[0]["decisions"]:
            mat = np.array([outcome(r, name, ratings) for r in rr])
            released, bad, joint, detail, complete, coherent, useful, added = map(
                int, mat.sum(0)
            )
            added_bad = int((mat[:, 1] * mat[:, -1]).sum())
            metrics.append(
                dict(
                    group=group,
                    policy=name,
                    n=len(rr),
                    released=released,
                    coverage=released / len(rr),
                    unsupported=bad,
                    unsupported_share=bad / released if released else None,
                    added=added,
                    added_bad=added_bad,
                    added_risk=added_bad / added if added else None,
                    complete=complete,
                    coherent=coherent,
                    useful=useful,
                    joint=joint,
                    joint_per_input=joint / len(rr),
                    joint_useful=detail,
                    joint_useful_per_input=detail / len(rr),
                )
            )
            totals = w @ mat
            n = w.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                draws[name] = dict(
                    joint_per_input=totals[:, 2] / n,
                    joint_useful_per_input=totals[:, 3] / n,
                    unsupported_share=totals[:, 1] / totals[:, 0],
                    coverage=totals[:, 0] / n,
                )
        for method, ref in [
            ("quality", "first"),
            ("quality", "ranked"),
            ("quality_natural", "first_natural"),
            ("quality_natural", "ranked_natural"),
        ]:
            for field, values in draws[method].items():
                delta = values - draws[ref][field]
                valid = delta[np.isfinite(delta)]
                ci = (
                    interval(valid)
                    if np.isfinite(delta[0]) and len(valid) > 1
                    else dict(estimate=None, lo=None, hi=None)
                )
                effects.append(
                    dict(
                        group=group,
                        method=method,
                        reference=ref,
                        metric=field,
                        valid_draws=max(len(valid) - 1, 0),
                        **ci
                    )
                )
    return metrics, effects


def common_edits(ledger, ratings):
    shared = [
        r for r in ledger if "quality" in r["outputs"] and "first" in r["outputs"]
    ]
    result = {}
    for name, rows in [
        ("both", shared),
        (
            "distinct",
            [r for r in shared if r["outputs"]["quality"] != r["outputs"]["first"]],
        ),
    ]:
        result[name] = dict(n=len(rows))
        for method in ["original", "quality", "first"]:
            cnt = Counter()
            for r in rows:
                cnt.update(indicators(ratings[r["outputs"][method]]))
            result[name][method] = dict(cnt)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reviews", nargs=2, type=Path)
    parser.add_argument("--resolved", type=Path)
    args = parser.parse_args()
    hashes = {str(p): digest(p) for p in args.reviews}
    stats, public, ratings = review(args.reviews)
    out = OUT / ("human-" + public["run"][8:20])
    if not out.exists():
        with TemporaryDirectory(dir=OUT) as tmp:
            d = Path(tmp)
            save(d / "agreement.json", stats)
            save(d / "input_hashes.json", hashes)
            if public["items"]:
                tpl = (
                    (REPO / "revision_adjudicate.html")
                    .read_text()
                    .replace("revision-resolved.json", "quality-resolved.json")
                    .replace(
                        "revision-adjudication-draft.json",
                        "quality-adjudication-draft.json",
                    )
                )
                (d / "Adjudicator.html").write_text(
                    tpl.replace(
                        "__DATA__",
                        json.dumps(public, ensure_ascii=True).replace("<", "\\u003c"),
                    )
                )
            d.rename(out)
    check(hashes)
    require(stats == load(out / "agreement.json"), "Prior results differ")
    if public["items"] and not args.resolved:
        print("Awaiting adjudication", len(public["items"]), out / "Adjudicator.html")
        return
    if args.resolved:
        hashes[str(args.resolved)] = digest(args.resolved)
    final = validate(
        load(args.resolved) if args.resolved else dict(run=public["run"], records=[]),
        public,
        ratings,
    )
    ledger = load(RESULT / "ledger.json")
    metrics, effects = human_metrics(ledger, final)
    if (out / "final").exists():
        raise FileExistsError("Evaluation already complete")
    with TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp)
        save(dest / "labels.json", final)
        save(dest / "hashes.json", hashes)
        csvfile(dest / "quality.csv", metrics)
        csvfile(dest / "paired.csv", effects)
        save(dest / "common_edits.json", common_edits(ledger, final))
        check(hashes)
        guard()
        dest.rename(out / "final")
    print(out / "final")


if __name__ == "__main__":
    main()
