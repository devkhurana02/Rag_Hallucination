"""Check adjudicated scores from the blinded forms and report aggregate diagnostics.

Run after quality_human.py with the path to its final directory. The frozen
policies are replayed from their original detector outputs, never refitted.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from quality_common import OUT, check, load, verify_stage
from quality_compare import MATCHED, RESULT, assemble, csvfile, require
from quality_review import REVIEW
from revision_policy import fingerprint
from revision_review import FIELDS
from revision_snapshot import verify


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def packet(path):
    return json.loads(path.read_text().split('id="dataset">')[1].split("</script>")[0])


def recover(final, items):
    """Join exports by displayed content, independently of the private alias file."""
    reviewers = {}
    for s in "AB":
        form = packet(REVIEW / f"Reviewer_{s}.html")
        data = load(REVIEW / f"quality-{s}.json")
        require(form["run"] == data["run"], "Wrong reviewer")
        ids = {r["id"]: fingerprint(r) for r in form["items"]}
        require(Counter(r["id"] for r in data["records"]) == Counter(ids.keys()), "Review IDs")
        reviewers[s] = {
            ids[r["id"]]: {k: r[k] for k in FIELDS} for r in data["records"]
        }
        require(len(ids) == len(items) and reviewers[s].keys() == items.keys(), "Review alignment")
    a, b = reviewers.values()
    form = packet(final.parent / "Adjudicator.html")
    chosen = load(final.parent / "quality-resolved.json")
    require(form["run"] == chosen["run"], "Wrong adjudication")
    todo = {h for h in a if a[h] != b[h] or "Unsure" in a[h].values()}
    require(Counter(r["id"] for r in chosen["records"]) == Counter(todo), "Adjudication IDs")
    labels = dict(a)
    labels.update({r["id"]: r["resolution"] for r in chosen["records"]})
    for h, values in labels.items():
        for k, allowed in FIELDS.items():
            require(values[k] in allowed and values[k] != "Unsure", "Invalid judgment")
            if a[h][k] == b[h][k] != "Unsure":
                require(values[k] == a[h][k], "Agreed rating changed")
    require(labels == load(final / "labels.json"), "Labels differ")
    return dict(**reviewers, adjudicated=labels)


def flags(label):
    s = label["grounding"] == "Supported"
    c = label["answer"] == "Complete"
    h = label["coherence"] == "Coherent"
    u = label["detail"] == "Useful explanation"
    return dict(supported=s, complete=c, coherent=h, useful=u, joint=s and c and h,
                joint_useful=s and c and h and u)


def rates(rows, labels, policy, draws):
    fields = ("released", "unsupported", "complete", "coherent", "useful", "joint",
              "joint_useful", "added", "added_bad")
    values = np.zeros((len(rows), len(fields)), dtype=int)
    for i, row in enumerate(rows):
        key = row["decisions"][policy]
        if key is None:
            continue
        f = flags(labels[key])
        added = not row["base"]
        bad = not f["supported"]
        values[i] = (1, bad, f["complete"], f["coherent"], f["useful"], f["joint"],
                     f["joint_useful"], added, added and bad)
    totals = dict(zip(fields, values.T, strict=True))
    counts = {k: int(v.sum()) for k, v in totals.items()}
    estimates = {}
    for metric, num, den in [
        ("coverage", "released", None),
        ("joint_per_input", "joint", None),
        ("joint_useful_per_input", "joint_useful", None),
        ("unsupported_share", "unsupported", "released"),
        ("added_risk", "added_bad", "added"),
    ]:
        denom = draws.sum(1) if den is None else draws @ totals[den]
        with np.errstate(invalid="ignore", divide="ignore"):
            estimates[metric] = (draws @ totals[num]) / denom
    return counts, estimates


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    if not np.isfinite(values[0]) or not len(valid):
        return dict(valid_draws=len(valid), estimate=None, lo=None, hi=None)
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return dict(valid_draws=len(valid), estimate=values[0], lo=lo, hi=hi)


def same_values(raw, computed):
    for k, v in computed.items():
        if v is None:
            require(raw[k] == "", f"Unexpected {k}")
        else:
            require(abs(float(raw[k]) - v) < 1e-12, f"Mismatch in {k}")


def edit_pairs(rows, labels, items, group):
    """Count transitions from first sentence to quality for the exact same draft."""
    for scope, source in (("before_matching", "outputs"), ("matched", "decisions")):
        pairs = []
        for row in rows:
            a, b = (row[source].get(m) for m in ("first", "quality"))
            if a and b and a != b:
                require(row["quality_extension"] and items[b]["response"].startswith(
                    items[a]["response"]), "Unmatched prefix")
                pairs.append((flags(labels[a]), flags(labels[b])))
        for k in flags(next(iter(labels.values()))):
            both, gain, loss, neither = [sum((a[k], b[k]) == pair for a, b in pairs)
                                         for pair in ((1, 1), (0, 1), (1, 0), (0, 0))]
            yield dict(group=group, scope=scope, metric=k, distinct_pairs=len(pairs),
                       both=both, first_only=loss, quality_only=gain, neither=neither)


def ranking_pool(rows, labels):
    """Post hoc ceiling using the human ratings. Keep the frozen releases and quotas."""
    results = []
    for name in ("qwen", "mistral"):
        cohort = [r for r in rows if r["model"] == name]
        pool = [r for r in cohort if not r["refusal"] and r["words"] > 0]
        released = [r for r in cohort if r["decisions"]["ranked"]]
        base = [r for r in cohort if r["base"]]
        require(all(r in pool and r["decisions"]["ranked"] == r["outputs"]["original"]
                    for r in released) and all(r in released for r in base), "Ranking pool")

        def supported(group):
            return sum(flags(labels[r["outputs"]["original"]])["supported"] for r in group)

        ceiling = supported(base) + min(len(released) - len(base), supported(pool) - supported(base))
        results.append(dict(group=name, eligible=len(pool), supported=supported(pool),
                            released=len(released), released_supported=supported(released),
                            max_supported=ceiling, min_unsupported=len(released) - ceiling))
    combined = {k: sum(r[k] for r in results) for k in results[0] if k != "group"}
    return [dict(group="all", **combined), *results]


def audit(final):
    check(load(OUT / "completed_checksums.json"))
    check(load(final.parent / "checksums.json"))
    check(load(final / "hashes.json"))
    verify()
    for stage in ("qwen", "mistral", "comparison", "review"):
        verify_stage(stage)
    ledger, items = assemble()
    require(ledger == load(RESULT / "ledger.json") and items == load(RESULT / "items.json"),
            "Decision replay")
    ratings = recover(final, items)
    labels = ratings["adjudicated"]
    scores = {(r["group"], r["policy"]): r for r in table(final / "quality.csv")}
    contrasts = table(final / "paired.csv")
    intervals, sensitivity, changes, extra = [], [], [], []
    for group in ("all", "qwen", "mistral"):
        rows = [r for r in ledger if group == "all" or r["model"] == group]
        clusters, idx, sizes = np.unique([r["article"] for r in rows], return_inverse=True,
                                         return_counts=True)
        n = len(clusters)
        require(n == 100 and np.all(sizes == (2 if group == "all" else 1)), "Unpaired inputs")
        # Aggregate resampling weights by source. Every method uses the same draws.
        w = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=5000)
        draws = np.vstack((np.ones(n, dtype=int), w))[:, idx]
        by_method = {}
        for method in rows[0]["decisions"]:
            counts, rates_by_key = rates(rows, labels, method, draws)
            by_method[method] = rates_by_key
            vals = {k: v[0] if np.isfinite(v[0]) else None for k, v in rates_by_key.items()}
            same_values(scores[group, method], dict(n=len(rows), **counts, **vals))
            for k, v in rates_by_key.items():
                intervals.append(dict(group=group, policy=method, metric=k, **interval(v)))
        for row in contrasts:
            if row["group"] == group:
                key = row["metric"]
                diff = by_method[row["method"]][key] - by_method[row["reference"]][key]
                same_values(row, interval(diff))
        for key in ("joint_per_input", "joint_useful_per_input", "unsupported_share"):
            diff = by_method["first"][key] - by_method["ranked"][key]
            extra.append(dict(group=group, method="first", reference="ranked",
                              metric=key, **interval(diff)))
        changes.extend(edit_pairs(rows, labels, items, group))
        for arm in MATCHED:
            for side, ratings_by_item in ratings.items():
                counts, _ = rates(rows, ratings_by_item, arm, draws[:1])
                sensitivity.append(dict(group=group, policy=arm, ratings=side,
                                        n=len(rows), **counts))
    return {"policy_intervals": intervals, "first_vs_ranked": extra,
            "ranking_pool": ranking_pool(ledger, labels),
            "edit_transitions": changes, "reviewer_sensitivity": sensitivity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final", type=Path)
    args = parser.parse_args()
    files = audit(args.final)
    dest = args.final / "supplement"
    with TemporaryDirectory(dir=args.final) as tmp:
        path = Path(tmp)
        for name, data in files.items():
            csvfile(path / f"{name}.csv", data)
        if dest.exists():
            for f in path.iterdir():
                target = dest / f.name
                if target.exists():
                    require(f.read_bytes() == target.read_bytes(), "Existing audit differs")
            for f in path.iterdir():
                if not (dest / f.name).exists():
                    with (dest / f.name).open("xb") as stream:
                        stream.write(f.read_bytes())
        else:
            path.rename(dest)
    print("Validated decisions, judgments, counts and paired intervals")


if __name__ == "__main__":
    main()
