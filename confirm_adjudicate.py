"""Build a blind reconciliation packet and cross-check pre-adjudication statistics."""

from collections import Counter
import json
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from confirm400 import ROOT, OUT as REPORT, load, write, checksum
from confirm_review import agreement, decode
from verbosity_predict import inputs
from verbosity_package import form
from calibration_adjudicate import DISPLAY


def reconcile(paths, resolution=None):
    stats = agreement(paths)
    rows = inputs(ROOT, REPORT / "generation_summary.json", 100)
    mapping = load(ROOT / "private_key.json")
    answers = {k: v["response"] for k, v in rows.items()}
    a, b = [
        decode(load(p), s, mapping, answers) for p, s in zip(paths, "AB", strict=True)
    ]
    run = "confirmresolve-" + "-".join(map(checksum, paths))
    keys = {i: mapping["A"]["keys"][i] for i, _ in stats["needs_adjudication"]}
    if resolution:
        final = decode(load(resolution), "C", {"C": dict(run=run, keys=keys)}, answers)
        if any(r["label"] == "Unsure" for r in final.values()):
            raise ValueError("Unresolved item")
        return {**a, **final}, stats, None
    tasks = []
    for alias, identity in keys.items():
        k = tuple(identity)
        tasks.append(
            dict(
                source_id=alias,
                **{
                    field: rows[k][field]
                    for field in ("question", "context", "response")
                },
                review_a=a[k],
                review_b=b[k],
                label="",
                spans=[],
                notes="",
            )
        )
    return None, stats, dict(run=run, records=tasks)


def main():
    paths = [REPORT / f"confirm400-{s}.json" for s in "AB"]
    rows = inputs(ROOT, REPORT / "generation_summary.json", 100)
    _, stats, task = reconcile(paths)
    path = REPORT / (
        "adjudicate-" + "-".join(checksum(p)[:12] for p in paths) + ".json"
    )
    if not path.exists():
        write(path, task)
    assert load(path) == task
    keys = load(ROOT / "private_key.json")
    texts = {k: v["response"] for k, v in rows.items()}
    a, b = [decode(load(p), slot, keys, texts) for p, slot in zip(paths, "AB")]
    x, y = [[d[k]["label"] for k in texts] for d in (a, b)]
    labels = ["Supported", "Unsupported", "Refusal", "Unsure"]
    assert abs(cohen_kappa_score(x, y) - stats["kappa"]) < 1e-12
    assert sum(i == j for i, j in zip(x, y)) / len(x) == stats["raw_agreement"]

    def chars(d):
        return {
            (k, i)
            for k, r in d.items()
            for s in r["spans"]
            for i in range(s["start"], s["end"])
        }

    left, right = chars(a), chars(b)
    assert (
        2 * len(left & right) / (len(left) + len(right)) == stats["character_micro_f1"]
    )
    items = task["records"]
    for r in items:
        u, v = r["review_a"], r["review_b"]
        r["reason"] = (
            "Verdict"
            if u["label"] != v["label"]
            else (
                "Span count" if len(u["spans"]) != len(v["spans"]) else "Span selection"
            )
        )
    priority = ["Verdict", "Span count", "Span selection"]
    items.sort(key=lambda r: priority.index(r["reason"]))
    stats.update(
        run=task["run"],
        labels=labels,
        rows_A_columns_B=confusion_matrix(x, y, labels=labels).tolist(),
        disputed_questions=len({r["question"] for r in items}),
        reasons=Counter(r["reason"] for r in items),
        exact_matches=len(rows) - len(items),
    )
    print(stats["rows_A_columns_B"], stats["reasons"])
    lines = [
        "# Adjudication index",
        "",
        "The order matches [the adjudication form](Adjudicator.html). Compare the evidence with the complete answer before choosing a final verdict. For each unsupported claim, mark the smallest unsupported phrase.",
        "",
        "| Item | Issue | A ID | A verdict | B ID | B verdict | Question |",
        "|---:|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(items, 1):
        u, v = r["review_a"], r["review_b"]
        lines.append(
            f"| {i} | {r['reason']} | {u['source_id']} | {u['label']} | {v['source_id']} | {v['label']} | {r['question']} |"
        )
    html = form(items, "resolved", "TEMP", 36, "confirm400")
    html = (
        html.replace("key='grounding-TEMP'", f"key='{task['run']}'")
        .replace("Evidence review · resolved", "Grounding adjudication")
        .replace(
            "Grounding review · Evidence study", "Confirmatory study · Adjudication"
        )
    )
    html = (
        html.replace("<option>Unsure</option>", "")
        .replace(
            "Use Unsure for cases needing adjudication.",
            "Resolve all cases before submitting.",
        )
        .replace("!!r.label &&", "!!r.label && r.label!=='Unsure' &&")
    )
    html = html.replace(
        "Work alone. Judge each draft against its passage, even if a question looks familiar.",
        "Read the evidence and answer. Compare both highlighted reviews below. Adopt one or mark your own decision above. Explain your choice in Notes.",
    ).replace(
        "Use a separate browser profile for each reviewer.",
        "Use Resume to load a saved export.",
    )
    html = (
        html.replace('<h1 id="question">', '<h2 id="issue"></h2><h1 id="question">')
        .replace("<footer>", '<main id="reviews"></main><footer>')
        .replace("el('jump').value=i;", "el('jump').value=i;" + DISPLAY)
    )
    html = html.replace(
        "a.download='confirm400-resolved.json';",
        "a.download=records.every(done)?'confirm400-resolved.json':'confirm400-progress.json';",
    )
    assert (
        task["run"] in html
        and "const data=" in html
        and "confirm400-progress.json" in html
    )
    for filename, text in [
        ("Adjudicator.html", html),
        ("disagreements.md", "\n".join(lines) + "\n"),
        ("pre_adjudication.json", json.dumps(stats, indent=2) + "\n"),
    ]:
        path = REPORT / filename
        if path.exists():
            if path.read_text() != text:
                raise FileExistsError(path)
        else:
            with path.open("x") as f:
                f.write(text)


if __name__ == "__main__":
    main()
