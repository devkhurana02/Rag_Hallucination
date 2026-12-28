"""Evaluate locked revision decisions against independent, adjudicated quality ratings.

Run from the private research workspace. All writes go to a new directory.
"""

from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import csv
import json
import numpy as np

from hhem_predict import check, digest, load, save, lines
from revision_snapshot import OUT, verify
from revision_adjudicate import DEST, paired, validate, FIELDS
from revision_review import tasks
from revision_evaluate import EVAL, compare, join, table
from revision_policy import fingerprint

FINAL = OUT / "human_final"
RESOLUTION = DEST / "revision-resolved.json"
ARMS = ("original", "selective", "first")
BUDGET = "15"
DRAWS = 5000
SEED = 42


def require(ok, message):
    if not ok:
        raise ValueError(message)


def indicators(label):
    require(
        set(label) == set(FIELDS)
        and all(
            label[k] in options and label[k] != "Unsure"
            for k, options in FIELDS.items()
        ),
        "Unresolved rating",
    )
    supported = label["grounding"] == "Supported"
    complete = label["answer"] == "Complete"
    coherent = label["coherence"] == "Coherent"
    useful = label["detail"] == "Useful explanation"
    joint = supported and complete and coherent
    return dict(
        supported=supported,
        complete=complete,
        coherent=coherent,
        useful=useful,
        bare=label["detail"] == "Bare answer",
        distracting=label["detail"] == "Distracting",
        partial=label["answer"] == "Partial",
        unanswered=label["answer"] == "None",
        joint=joint,
        joint_useful=joint and useful,
    )


def snapshot():
    files = {
        str(p): digest(p)
        for p in OUT.rglob("*")
        if p.is_file() and not p.name.startswith(".") and FINAL not in p.parents
    }
    require(str(RESOLUTION) in files, "Missing adjudication export")
    return files


def read_reviews():
    check(load(DEST / "checksums.json"))
    stats, public, ab, _ = paired()
    require(stats == load(DEST / "agreement.json"), "Agreement mismatch")
    payload = load(RESOLUTION)
    final = validate(payload, public, ab)
    items, links = tasks()
    require(items.keys() == links.keys() == final.keys(), "Missing reviews")
    for h, t in items.items():
        require(fingerprint(t) == h, "Changed text")
        indicators(final[h])
    decisions = []
    for v in public["items"]:
        h = v["id"]
        for k in v["pending"]:
            val = final[h][k]
            decisions.append(
                dict(dimension=k, a=ab[0][h][k], b=ab[1][h][k], resolved=val)
            )
    require(len(decisions) == stats["pending_fields"], "Missing adjudicated fields")
    return items, links, dict(A=ab[0], B=ab[1], final=final), stats, decisions


def index_reviews(items, links, rows, data):
    """Match by key plus exact content. One rating can serve multiple identical outputs."""
    expected = {
        r["key"]
        for r in rows
        if r["proposals"]["selective"]["actions"][BUDGET] == "revised"
    }
    bykey = {r["key"]: r for r in rows}
    pairs = {}
    for h, refs in links.items():
        for ref in refs:
            key, m = tuple(ref["key"]), ref["variant"]
            require(
                key in expected and m in ARMS and (key, m) not in pairs,
                "Stray or duplicate review",
            )
            src = data[key]
            if m == "original":
                answer = src["response"]
            else:
                p = bykey[key]["proposals"][m]
                require(p["actions"][BUDGET] == "revised", "Unreleased comparison")
                answer = p["response"]
            require(
                items[h]
                == dict(
                    question=src["question"], context=src["context"], response=answer
                ),
                "Wrong review content",
            )
            pairs[key, m] = h
    require(
        set(pairs) == {(key, m) for key in expected for m in ARMS}, "Incomplete triples"
    )
    return pairs


def matched(rows, items, ids, ratings):
    out = []
    for row in rows:
        key = row["key"]
        if (key, "original") not in ids:
            continue
        record = dict(
            key=key,
            cluster=row["cluster"],
            model=row["model"],
            style=row["style"],
            archived_bad=row["y"],
        )
        for m in ARMS:
            h = ids[key, m]
            old = row["y"] if m == "original" else row["measures"][h]["residual"]
            record[m] = dict(
                id=h,
                rating=ratings[h],
                words=len(items[h]["response"].split()),
                proxy_bad=old,
                **indicators(ratings[h])
            )
        out.append(record)
    return out


def summarize(arm):
    require(len(arm) > 0, "Empty arm")
    cols = indicators(arm[0]["rating"])
    return dict(
        n=len(arm),
        **{k: sum(int(x[k]) for x in arm) for k in cols},
        words=sum(x["words"] for x in arm),
        median_words=median(x["words"] for x in arm),
        proxy_bad=sum(x["proxy_bad"] for x in arm),
        unmarked_but_unsupported=sum(
            not x["proxy_bad"] and not x["supported"] for x in arm
        ),
        marked_but_supported=sum(x["proxy_bad"] and x["supported"] for x in arm)
    )


def groups(rows):
    for name, rr in [
        ("all", rows),
        ("qwen", [r for r in rows if r["model"] == "qwen"]),
        ("mistral", [r for r in rows if r["model"] == "mistral"]),
        (
            "different_edits",
            [r for r in rows if r["first"]["id"] != r["selective"]["id"]],
        ),
    ]:
        if rr:
            yield name, rr


def weights(rows):
    clusters, idx = np.unique([r["cluster"] for r in rows], return_inverse=True)
    n = len(clusters)
    draws = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=DRAWS)
    return np.vstack([np.ones(n), draws])[:, idx]


def interval(v):
    require(np.isfinite(v).all(), "Undefined bootstrap estimate")
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return dict(estimate=float(v[0]), lo=float(lo), hi=float(hi))


def contrasts(rows):
    w = weights(rows)
    result = []
    for m, ref in [
        ("selective", "original"),
        ("first", "original"),
        ("selective", "first"),
    ]:
        for metric in [
            "supported",
            "complete",
            "coherent",
            "useful",
            "joint",
            "joint_useful",
        ]:
            d = np.array([int(r[m][metric]) - int(r[ref][metric]) for r in rows])
            result.append(
                dict(
                    method=m,
                    reference=ref,
                    metric=metric,
                    n=len(rows),
                    gains=int((d > 0).sum()),
                    losses=int((d < 0).sum()),
                    ties=int((d == 0).sum()),
                    **interval((w @ d) / w.sum(axis=1))
                )
            )
    return result


def bounds(taken, bad, unknown):
    require(0 <= bad <= bad + unknown <= taken, "Impossible risk")
    return dict(
        risk_min=bad / taken if taken else None,
        risk_max=(bad + unknown) / taken if taken else None,
    )


def policy_rows(rows, arms, ids, ratings):
    """Substitute new human grounding judgments only for exactly reviewed edits."""
    enrolled = {(key, h) for (key, m), h in ids.items() if m != "original"}
    ledgers = {}
    for method, arm in arms.items():
        out = []
        for r, a in zip(rows, arm, strict=True):
            k = r["key"]
            require(k == a["key"], "Row order mismatch")
            if a["edit"]:
                proposal = r["proposals"][
                    "selective" if method == "fixed_length" else method
                ]
                h = proposal["sha256"]
                reviewed = (k, h) in enrolled
                y = int(not indicators(ratings[h])["supported"]) if reviewed else None
            else:
                reviewed = False
                y = a["y"] if a["take"] else None
            out.append(
                dict(
                    key=k,
                    cluster=r["cluster"],
                    model=r["model"],
                    style=r["style"],
                    take=a["take"],
                    edit=a["edit"],
                    new_review=reviewed,
                    bad=y,
                    proxy=a["residual"],
                )
            )
        ledgers[method] = out
    return ledgers


def policy_summary(arm):
    n = len(arm)
    take = [r for r in arm if r["take"]]
    edits = [r for r in take if r["edit"]]
    unknown = sum(r["bad"] is None for r in take)
    bad = sum(r["bad"] == 1 for r in take)
    require(
        unknown == len(edits) - sum(r["new_review"] for r in edits),
        "Missing historical label",
    )
    return dict(
        n=n,
        released=len(take),
        coverage=len(take) / n,
        edits=len(edits),
        rated_edits=len(edits) - unknown,
        unsupported_edits_known=sum(r["bad"] == 1 for r in edits),
        unrated_edits=unknown,
        unsupported_known=bad,
        proxy_bad=sum(r["proxy"] for r in take),
        **bounds(len(take), bad, unknown)
    )


def policy_intervals(rows, ledgers):
    w = weights(rows)
    metrics = {}
    for name in ["original", "selective", "ranked", "same_ids", "first_on_matched"]:
        arm = ledgers[name]
        require(all(r["bad"] is not None for r in arm if r["take"]), "Unrated output")
        k = w @ np.array([r["take"] for r in arm])
        e = w @ np.array([r["bad"] == 1 for r in arm])
        metrics[name] = dict(
            coverage=k / w.sum(axis=1),
            risk=e / k,
            supported_per_input=(k - e) / w.sum(axis=1),
        )
    return [
        dict(
            method="selective", reference=ref, metric=k, **interval(v - metrics[ref][k])
        )
        for ref in metrics
        if ref != "selective"
        for k, v in metrics["selective"].items()
    ]


def policy_analysis(rows, ids, ratings):
    with (EVAL / "overall.csv").open() as f:
        saved = {
            (r["budget"], r["method"]): r
            for r in csv.DictReader(f)
            if r["cohort"] == "confirm400"
        }
    summary, bygroup = [], []
    for b in ("10", "15", "20", "25"):
        ledger = policy_rows(rows, compare(rows, b), ids, ratings)
        for m, arm in ledger.items():
            v = policy_summary(arm)
            require(
                all(int(saved[b, m][k]) == v[k] for k in ("released", "edits"))
                and int(saved[b, m]["bad_known"]) == v["proxy_bad"],
                "Prior comparison differs",
            )
            summary.append(dict(budget=b, method=m, **v))
        if b == BUDGET:
            # Hold the rescue population fixed. This is not the 113-edit first-sentence policy.
            ledger["first_on_matched"] = [
                f if s["edit"] else o
                for f, s, o in zip(
                    ledger["first"],
                    ledger["selective"],
                    ledger["original"],
                    strict=True,
                )
            ]
            require(
                all(
                    s["edit"] == f["edit"]
                    for s, f in zip(
                        ledger["selective"], ledger["first_on_matched"], strict=True
                    )
                ),
                "Unmatched first-sentence control",
            )
            summary.append(
                dict(
                    budget=b,
                    method="first_on_matched",
                    **policy_summary(ledger["first_on_matched"])
                )
            )
            ci = policy_intervals(rows, ledger)
            for m in ["original", "selective", "first_on_matched"]:
                for model in ("qwen", "mistral"):
                    for style in ("short", "detailed"):
                        arm = [
                            r
                            for r in ledger[m]
                            if r["model"] == model and r["style"] == style
                        ]
                        bygroup.append(
                            dict(
                                budget=b,
                                method=m,
                                model=model,
                                style=style,
                                **policy_summary(arm)
                            )
                        )
    return summary, bygroup, ci


def run():
    if FINAL.exists():
        raise FileExistsError(
            "Use a fresh archive copy. Completed results are preserved."
        )
    inputs = snapshot()
    items, links, labels, stats, decisions = read_reviews()
    cohorts, data = join()
    rows = cohorts["confirm400"]
    ids = index_reviews(items, links, rows, data)
    by_rater = {rater: matched(rows, items, ids, y) for rater, y in labels.items()}
    records = by_rater["final"]
    require(
        len(rows) == 399 and len(records) == 19 and len(items) == 42,
        "Unexpected study size",
    )
    require(all(r["style"] == "detailed" for r in records), "Unexpected style")
    require(
        all(r["original"]["supported"] == (not r["archived_bad"]) for r in records),
        "Original ratings diverged. Reconcile before estimating mixed-round policy risk.",
    )
    summary = [
        dict(rater=rater, group=g, method=m, **summarize([r[m] for r in rr]))
        for rater, allrows in by_rater.items()
        for g, rr in groups(allrows)
        for m in ARMS
    ]
    policies, bygroup, ci = policy_analysis(rows, ids, labels["final"])
    metadata = dict(
        run=stats["run"],
        resolved_items=stats["pending_items"],
        resolved_fields=len(decisions),
        agreed_fields=stats["matches"],
        unique_texts=len(items),
        matched_cases=len(records),
        questions=len({r["key"][1] for r in records}),
        articles=len({r["cluster"] for r in records}),
        identical_edits=sum(r["first"]["id"] == r["selective"]["id"] for r in records),
        bootstrap=dict(
            draws=DRAWS, seed=SEED, cluster="article", interval="paired percentile 95%"
        ),
        original_files_checked=len(load(OUT / "original_hashes.json")),
        revision_files_checked=len(inputs),
    )
    with TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp)
        save(dest / "study.json", metadata)
        save(
            dest / "final_labels.json", dict(run=stats["run"], ratings=labels["final"])
        )
        save(dest / "matched_cases.json", records)
        table(dest / "quality.csv", summary)
        table(dest / "paired_differences.csv", contrasts(records))
        table(dest / "policies.csv", policies)
        table(dest / "subgroups.csv", bygroup)
        table(dest / "policy_intervals.csv", ci)
        table(dest / "adjudications.csv", decisions)
        save(dest / "input_hashes.json", inputs)
        hashes = {str(FINAL / p.name): digest(p) for p in dest.iterdir()}
        hashes[str(Path(__file__))] = digest(__file__)
        save(dest / "checksums.json", hashes)
        check(inputs)
        verify()
        dest.rename(FINAL)
    check(hashes)
    print(metadata)
    for r in summary:
        if r["rater"] == "final" and r["group"] == "all":
            print(r)
    print(FINAL)


if __name__ == "__main__":
    run()
