"""Exploratory follow-up. Never write into the frozen results directory."""

from collections import Counter
from pathlib import Path
import json
import sys
from scipy.stats import binomtest
from evaluate_shift import (
    BASE,
    INPUT,
    OUTPUT,
    META,
    check,
    digest,
    evaluate,
    fit,
    labeled,
    read,
    save,
)

ROOT = Path("reports/exploratory")
FINAL = Path("reports/shift_final")


def verify_original():
    for line in (ROOT / "original.sha256").read_text().splitlines():
        checksum, path = line.split(maxsplit=1)
        if digest(Path(path)) != checksum:
            raise ValueError(f"Changed original file {path}")


def run(labels):
    verify_original()
    provenance = json.loads((FINAL / "provenance.json").read_text())
    for path in [INPUT, OUTPUT, BASE, META, Path("evaluate_shift.py")]:
        if digest(path) != provenance[path.name]:
            raise ValueError(f"Different input {path}")
    if digest(labels) != provenance["grounding-review-completed.json"]:
        raise ValueError("Different review export")
    annotations, original, _ = check(labels)
    train, _ = labeled("calibration", annotations)
    policies = {b: fit(train, b / 100) for b in (10, 15, 20, 25)}
    if policies[10] != json.loads((FINAL / "policy.json").read_text()):
        raise ValueError("Frozen policy failed replication")
    test, refused = labeled("evaluation", annotations)
    baseline = [p for r in test for p in original[r["source_id"]]]
    sources = {r["source_id"]: r for r in read(INPUT)}
    cases = {}
    for line in (ROOT / "cases.tsv").read_text().splitlines():
        key, category, explanation = line.split("\t")
        cases[key] = (category, explanation)
    misses = {i for i, r in enumerate(test) if r["target"] and not r["predicted"]}
    assert len(misses) == 25 and {test[i]["source_id"] for i in misses} == set(cases)
    results, decisions = {}, {}
    for b, policy in policies.items():
        q, prob, d = evaluate(test, policy)
        decisions[b] = d.tolist()
        s = q["selective"]
        if s["accepted"]:
            interval = binomtest(s["errors"], s["accepted"]).proportion_ci(
                method="wilson"
            )
            s["risk_wilson95"] = list(interval)
        s["false_support"] = sum(
            int(r["target"]) for r, v in zip(test, d) if v == "Supported"
        )
        s["false_alarm"] = s["errors"] - s["false_support"]
        results[b] = dict(
            policy=policy,
            qwen=s,
            original=evaluate(baseline, policy)[0]["selective"],
            raw_misses=dict(Counter(decisions[b][i] for i in misses)),
        )
        print(b, s, results[b]["raw_misses"])
    audit = []
    for i, r in enumerate(test):
        key = r["source_id"]
        audit.append(
            dict(
                source_id=key,
                target=r["target"],
                raw=r["score"],
                calibrated=float(prob[i]),
                raw_miss=i in misses,
                decisions={b: d[i] for b, d in decisions.items()},
            )
        )
    save(
        ROOT / "sensitivity.json",
        dict(budgets=results, refusals=refused, answers=audit),
    )
    lines = [
        "# Review of 25 raw false negatives",
        "",
        "One primary interpretation per answer. Categories are exploratory. Original verdicts are unchanged.",
        "Scores are raw and calibrated. Decisions follow the 15%, 20%, 25% budgets in that order.",
    ]
    categories = Counter()
    for i in sorted(misses):
        r = test[i]
        key = r["source_id"]
        source = sources[key]
        category, note = cases[key]
        categories[category, decisions[15][i]] += 1
        lines.extend(
            [
                "",
                f"## {key} · {category}",
                "",
                source["question"],
                "",
                "Answer — " + source["response"],
                "",
                "Annotated text — " + " | ".join(s["text"] for s in r["gold"]),
                "",
                note,
                "",
                f"Scores {r['score']:.6g} → {prob[i]:.4f}. Decisions "
                + " / ".join(decisions[b][i] for b in (15, 20, 25)),
                "",
                "<details><summary>Original evidence</summary>",
                "",
                *["    " + line for line in source["context"].splitlines()],
                "",
                "</details>",
            ]
        )
    (ROOT / "misses.md").write_text("\n".join(lines) + "\n")
    print(categories)
    verify_original()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
