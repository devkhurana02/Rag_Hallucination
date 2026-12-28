"""Join locked actions to original human marks. Post-edit outcomes are proxies."""

from collections import Counter, defaultdict
from pathlib import Path
import csv, re, json, math
import numpy as np

import hhem_cohorts as archive
from hhem_predict import check, digest, save, load, lines
from revision_policy import (
    originals,
    render,
    overlaps,
    fingerprint,
    disposition,
    METHODS,
    gate,
)
from revision_recheck import DECISIONS, FREEZE
from revision_snapshot import OUT, verify

EVAL = OUT / "evaluation"
ARMS = ("original", *METHODS, "fixed_length", "same_ids", "ranked")


def gold(data):
    """Recover the actual resolution for every reviewed answer with available spans."""
    archive.original()
    out = {}
    for stage in ["verbosity", "calibration400", "confirm400"]:
        report = Path("reports") / stage
        if stage == "verbosity":
            refs = load("reports/length_aware/evaluation/checksums.json")
            paths = [
                next(Path(p) for p in refs if Path(p).name == f"review-{s}.json")
                for s in "AB"
            ]
            g, _, pending = archive.verbosity_eval.reviews(
                paths, archive.verbosity_eval.inputs(), report / "resolved.json"
            )
        else:
            paths = [report / f"{stage}-{s}.json" for s in "AB"]
            resolved = report / f"{stage}-resolved.json"
            if stage == "confirm400":
                g, _, pending = archive.confirm_adjudicate.reconcile(paths, resolved)
            else:
                g, _, pending = archive.cal.reconcile(
                    paths, archive.calibration_predict.validate_sources(), resolved
                )
        if pending:
            raise ValueError("Incomplete resolution")
        for row in archive.controlled(None, stage):
            k = row["key"]
            v = g[k[1:]]
            if v["label"] != ("Unsupported" if row["target"] else "Supported"):
                raise ValueError(k)
            out[k] = dict(cluster=row["cluster"], y=row["target"], marks=v["spans"])
    for role in ["calibration", "evaluation"]:
        for r in archive.shift_rows(None, role):
            out[r["key"]] = dict(
                cluster=r["cluster"], y=r["target"], marks=None if r["target"] else []
            )
    for r in lines("data/test.jsonl"):
        out["benchmark", r["id"]] = dict(
            cluster=r["source_id"], y=r["target"], marks=r["labels"]
        )
    if len(out) != 2051 or len(data) != 2078 or not set(out) <= set(data):
        raise ValueError("Cohort mismatch")
    for k, v in out.items():
        if v["marks"] is None:
            continue
        t = data[k]["response"]
        if bool(v["y"]) != bool(v["marks"]) or any(
            not 0 <= s["start"] < s["end"] <= len(t)
            or t[s["start"] : s["end"]] != s["text"]
            or not s["text"].strip()
            for s in v["marks"]
        ):
            raise ValueError(k)
    return out


def project(text, ranges, marks):
    """Count mixed spans conservatively and give word credit only to intact unmarked words."""
    if not ranges:
        raise ValueError("Empty revision")
    prev = 0
    for a, b in ranges:
        if not prev <= a < b <= len(text) or not text[a:b].strip():
            raise ValueError("Invalid character ranges")
        prev = b
    if marks is None:
        return dict(residual=None, marks=None, left=None, unmarked=None, kept=None)
    left = sum(any(overlaps(text, a, b, [s]) for a, b in ranges) for s in marks)
    words = [
        m.span()
        for m in re.finditer(r"\S+", text)
        if not overlaps(text, *m.span(), marks)
    ]
    kept = sum(any(a <= s < t <= b for a, b in ranges) for s, t in words)
    return dict(
        residual=int(left > 0),
        marks=len(marks),
        left=left,
        unmarked=len(words),
        kept=kept,
    )


def safe_ratio(a, b):
    return a / b if b else None


def record(r, b, method, rank=None):
    k = r["key"]
    original = r["original"]
    already = original["decisions"][b] == 0
    p = r["proposals"].get(method, r["proposals"]["selective"])
    if method == "original":
        act = "unchanged" if already else "withheld"
    elif method == "ranked":
        act = "unchanged" if already else ("unmodified" if k in rank else "withheld")
    elif method == "same_ids":
        act = p["actions"][b]
        if act == "revised":
            act = "unmodified"
    else:
        act = p["fixed_actions" if method == "fixed_length" else "actions"][b]
    take = act in ("unchanged", "revised", "unmodified")
    edit = act == "revised"
    if take and already != (act == "unchanged") or already and not take:
        raise ValueError("Original release changed")
    facts = dict(
        key=k,
        cluster=r["cluster"],
        model=r["model"],
        style=r["style"],
        budget=b,
        method=method,
        decision=original["decisions"][b],
        action=act,
        take=int(take),
        edit=int(edit),
        y=r["y"],
        words=original["words"],
        out_words=p["words"] if edit else original["words"] if take else 0,
    )
    if edit:
        facts.update(r["measures"][p["sha256"]])
    elif take:
        facts.update(residual=r["y"])
    else:
        facts.update(residual=None)
    return facts


def summarize(rows):
    n = len(rows)
    released = [r for r in rows if r["take"]]
    added = [r for r in released if r["decision"] != 0]
    edits = [r for r in rows if r["edit"]]
    bad = sum(r["residual"] == 1 for r in released)
    unknown = sum(r["residual"] is None for r in released)
    wrong = sum(r["residual"] == 1 for r in added)
    measured = [r for r in edits if r["marks"] is not None]

    def total(field, subset=measured):
        return sum(r[field] for r in subset)

    return dict(
        n=n,
        unsupported=total("y", rows),
        released=len(released),
        coverage=len(released) / n,
        bad_known=bad,
        unknown=unknown,
        risk_low=safe_ratio(bad, len(released)),
        risk_high=safe_ratio(bad + unknown, len(released)),
        clean_known=len(released) - bad - unknown,
        added=len(added),
        edits=len(edits),
        added_original_bad=total("y", added),
        added_bad_known=wrong,
        added_risk_low=safe_ratio(wrong, len(added)),
        added_risk_high=safe_ratio(wrong + unknown, len(added)),
        all_marks_removed=sum(r["y"] and r["residual"] == 0 for r in edits),
        from_flags=sum(r["decision"] == 1 for r in added),
        from_abstentions=sum(r["decision"] == -1 for r in added),
        marked_spans=total("marks"),
        retained_spans=total("left"),
        unmarked_words=total("unmarked"),
        kept_unmarked=total("kept"),
        unmarked_retention=safe_ratio(total("kept"), total("unmarked")),
        original_edit_words=total("words", edits),
        revised_words=total("out_words", edits),
        word_retention=safe_ratio(total("out_words", edits), total("words", edits)),
    )


def paired(arms):
    rows = arms["original"]
    if any(r["take"] and r["residual"] is None for rr in arms.values() for r in rr):
        return []
    groups, idx = np.unique([r["cluster"] for r in rows], return_inverse=True)
    n = len(groups)
    weights = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=5000),
        ]
    )

    def stat(arm):
        if [r["key"] for r in arm] != [r["key"] for r in rows]:
            raise ValueError("Unpaired comparison")
        m = np.zeros((n, 5))
        for i, r in zip(idx, arm, strict=True):
            m[i] += [
                1,
                r["take"],
                r["residual"] == 1,
                r["edit"],
                r["edit"] and r["residual"] == 1,
            ]
        N, k, e, a, x = (weights @ m).T
        with np.errstate(divide="ignore", invalid="ignore"):
            return dict(
                coverage=k / N, risk=e / k, clean_per_input=(k - e) / N, edit_risk=x / a
            )

    values = {name: stat(arm) for name, arm in arms.items()}
    out = []
    for other in arms:
        contrasts = (
            ["edit_risk"]
            if other == "selective"
            else ["coverage", "risk", "clean_per_input"]
        )
        for name in contrasts:
            a = values["selective"][name]
            if other != "selective":
                a = a - values[other][name]
            valid = a[1:][np.isfinite(a[1:])]
            if not np.isfinite(a[0]) or not len(valid):
                continue
            lo, hi = np.percentile(valid, [2.5, 97.5])
            out.append(
                dict(
                    reference=other if other != "selective" else "absolute",
                    metric=name,
                    estimate=a[0],
                    lo=lo,
                    hi=hi,
                    valid=len(valid),
                    clusters=n,
                )
            )
    return out


def table(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def join():
    verify()
    check(load(FREEZE)["hashes"])
    data = originals()
    targets = gold(data)
    old = {
        (r["id"], r["model"], r["style"]): r["predictions"]["combined"]
        for r in load("reports/confirm400/evaluation/responses.json")
    }
    cohorts = defaultdict(list)
    seen = set()
    for row in lines(DECISIONS):
        k = tuple(row["key"])
        base = row["original"]
        src = data[k]
        if (
            k in seen
            or fingerprint(src) != base["sha256"]
            or base["score"] != src["score"]
        ):
            raise ValueError(k)
        seen.add(k)
        if k not in targets:
            continue
        if k[0] == "confirm400":
            prior = old[k[1:]]
            if prior["decisions"]["global"] != base["decisions"] or not math.isclose(
                prior["probability"], base["p"], abs_tol=1e-12
            ):
                raise ValueError("Frozen baseline replay failed")
        row.update(
            targets[k], key=k, model=src["model"], style=src["style"], measures={}
        )
        text = src["response"]
        for name, p in row["proposals"].items():
            for b in base["decisions"]:
                if p["actions"][b] != disposition(base, p, b):
                    raise ValueError("Release mismatch")
            if p["reason"] == "proposed":
                if (
                    render(text, p["ranges"]) != p["response"]
                    or p["words"] >= base["words"]
                    or fingerprint(dict(src, response=p["response"])) != p["sha256"]
                ):
                    raise ValueError("Edit replay failed")
                row["measures"][p["sha256"]] = project(text, p["ranges"], row["marks"])
        group = k[0] if k[0] != "shift" else "shift_" + src["style"]
        cohorts[group].append(row)
    if seen != set(data):
        raise ValueError("Missing records")
    return cohorts, data


def compare(rows, b):
    first = [record(r, b, "selective") for r in rows]
    k = sum(r["take"] for r in first)
    order = sorted(rows, key=lambda r: (r["original"]["p"], r["key"]))
    selected = {r["key"] for r in order[:k]}
    arms = {m: [record(r, b, m, selected) for r in rows] for m in ARMS}
    if (
        not sum(r["take"] for r in arms["ranked"])
        == sum(r["take"] for r in arms["same_ids"])
        == k
    ):
        raise ValueError("Unmatched counterfactual")
    return arms


def evaluate():
    cohorts, data = join()
    overall, subgroups, intervals, trace, funnel = [], [], [], [], []
    for group, rows in cohorts.items():
        for b in rows[0]["original"]["decisions"]:
            arms = compare(rows, b)
            keys = dict(cohort=group, budget=b)
            for method, arm in arms.items():
                overall.append(dict(**keys, method=method, **summarize(arm)))
                if group in ["confirm400", "verbosity", "calibration400"]:
                    for m in ["qwen", "mistral"]:
                        for s in ["short", "detailed"]:
                            part = [
                                r for r in arm if r["model"] == m and r["style"] == s
                            ]
                            subgroups.append(
                                dict(
                                    **keys,
                                    method=method,
                                    model=m,
                                    style=s,
                                    **summarize(part),
                                )
                            )
                if method in METHODS:
                    for reason, count in sorted(
                        Counter(r["action"] for r in arm).items()
                    ):
                        funnel.append(
                            dict(**keys, method=method, reason=reason, n=count)
                        )
                if method == "selective":
                    trace.extend(dict(cohort=group, **r) for r in arm)
            intervals.extend(dict(**keys, **v) for v in paired(arms))
    EVAL.mkdir(exist_ok=False)
    for name, rows in [
        ("overall", overall),
        ("subgroups", subgroups),
        ("intervals", intervals),
        ("funnel", funnel),
    ]:
        table(EVAL / (name + ".csv"), rows)
    with (EVAL / "outcomes.jsonl").open("x") as f:
        for r in trace:
            print(json.dumps(r, allow_nan=False), file=f)
    verify()
    save(
        EVAL / "checksums.json",
        {str(p): digest(p) for p in [FREEZE, Path(__file__), *sorted(EVAL.iterdir())]},
    )
    for r in overall:
        if r["budget"] in ("15", "native") and (
            r["method"] in ("original", "selective") or r["cohort"] == "confirm400"
        ):
            print(
                *(
                    r[k]
                    for k in (
                        "cohort",
                        "method",
                        "n",
                        "released",
                        "bad_known",
                        "unknown",
                        "added",
                        "added_original_bad",
                        "added_bad_known",
                        "kept_unmarked",
                        "unmarked_words",
                    )
                )
            )


if __name__ == "__main__":
    evaluate()
