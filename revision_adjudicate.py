"""Audit paired revision reviews, package disagreements or validate an adjudicator export."""

import argparse
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from hhem_predict import check, digest, load, save, text_hash
from revision_review import REVIEW, REPO, FIELDS, compare, decode, tasks, packet
from revision_snapshot import OUT, verify

NAMES = dict(
    grounding="Grounding",
    answer="Completeness",
    coherence="Coherence",
    detail="Detail usefulness",
)
DEST = REVIEW / "adjudication"
PATHS = [REVIEW / f"revision-{slot}.json" for slot in "AB"]


def pending(a, b):
    return [k for k in FIELDS if a[k] != b[k] or a[k] == "Unsure"]


def summaries(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Incomplete pair set")
    n = len(a)
    result = {}
    for k, categories in FIELDS.items():
        cells = Counter((a[h][k], b[h][k]) for h in a)
        left = Counter(a[h][k] for h in a)
        right = Counter(b[h][k] for h in a)
        m = sum(cells[c, c] for c in categories)
        chance = sum(left[c] * right[c] for c in categories)
        result[k] = dict(
            n=n,
            matches=m,
            disagreements=n - m,
            agreement=m / n,
            expected=chance / n**2,
            kappa=(m * n - chance) / (n * n - chance) if chance != n * n else None,
            pending=sum(k in pending(a[h], b[h]) for h in a),
            labels=categories,
            matrix=[[cells[i, j] for j in categories] for i in categories],
        )
    dist = Counter(len(pending(a[h], b[h])) for h in a)
    return dict(
        items=n,
        exact=sum(a[h] == b[h] for h in a),
        fully_resolved=dist[0],
        pending_items=n - dist[0],
        pending_fields=sum(i * j for i, j in dist.items()),
        matches=sum(x["matches"] for x in result.values()),
        comparisons=n * len(FIELDS),
        unsure=sum(
            r[k] == "Unsure" for rows in [a, b] for r in rows.values() for k in FIELDS
        ),
        fields=result,
        matrix_order="Reviewer A rows, reviewer B columns",
    )


def paired():
    verify()
    for p in [
        OUT / "audit.json",
        OUT / "inference.json",
        OUT / "evaluation/checksums.json",
        OUT / "diagnostics/checksums.json",
        REVIEW / "checksums.json",
    ]:
        x = load(p)
        check(x.get("hashes", x))
    key = load(REVIEW / "private_key.json")
    items, links = tasks()
    if key["links"] != json.loads(json.dumps(links)):
        raise ValueError("The mapping to original answers has changed")
    labels = []
    notes = []
    for s, p in zip("AB", PATHS, strict=True):
        public, ref = packet(items, s)
        html = (REVIEW / f"revision-{s}.html").read_text()
        stored = json.loads(html.split('id="dataset">')[1].split("</script>")[0])
        if ref != key[s] or stored != public:
            raise ValueError("Changed review packet")
        export = load(p)
        labels.append(decode(export, ref))
        notes.append(
            {ref["aliases"][r["id"]]: r.get("notes", "") for r in export["records"]}
        )
        if not all(isinstance(x, str) for x in notes[-1].values()):
            raise ValueError("Invalid reviewer notes")
    run = text_hash(json.dumps([digest(p) for p in PATHS]))
    path = REVIEW / ("disputes-" + run[:12] + ".json")
    if not path.exists():
        compare(PATHS)
    baseline = load(path)
    a, b = labels
    stats = summaries(a, b)
    stats["run"] = run
    stats["questions"] = len({r["question"] for r in items.values()})
    disputes = {h for h in items if pending(a[h], b[h])}
    if baseline["run"] != run or Counter(
        r["id"] for r in baseline["records"]
    ) != Counter(disputes):
        raise ValueError("Dispute set mismatch")
    for k, f in stats["fields"].items():
        ref = baseline["agreement"][k]
        if (ref["matches"], ref["n"]) != (f["matches"], f["n"]) or not (
            ref["kappa"] == f["kappa"]
            or isclose(ref["kappa"], f["kappa"], abs_tol=1e-12)
        ):
            raise ValueError("Independent agreement check failed")
    rows = []
    for v in baseline["records"]:
        h = v["id"]
        if (
            v["review_a"] != a[h]
            or v["review_b"] != b[h]
            or any(v[k] != x for k, x in items[h].items())
        ):
            raise ValueError("Stale dispute data")
        rows.append(
            dict(
                id=h,
                **items[h],
                pending=pending(a[h], b[h]),
                review_a=a[h],
                review_b=b[h],
                notes_a=notes[0][h],
                notes_b=notes[1][h],
            )
        )
    public = dict(
        run=run,
        names=NAMES,
        choices={
            k: [s for s in choices if s != "Unsure"] for k, choices in FIELDS.items()
        },
        items=rows,
    )
    return stats, public, labels, path


def validate(payload, public, labels):
    """Return the reconciled ratings in memory. Never write over human exports."""
    refs = {r["id"]: r for r in public["items"]}
    if payload["run"] != public["run"] or Counter(
        r["id"] for r in payload["records"]
    ) != Counter(refs.keys()):
        raise ValueError("Wrong run or missing, duplicate or unexpected items")
    a, b = labels
    if a.keys() != b.keys() or set(refs) != {h for h in a if pending(a[h], b[h])}:
        raise ValueError("Dispute list mismatch")
    final = {h: dict(r) for h, r in a.items()}
    for r in payload["records"]:
        h = r["id"]
        resolved = r["resolution"]
        if set(resolved) != set(FIELDS) or not isinstance(r.get("notes", ""), str):
            raise ValueError("Invalid resolution format")
        for k, v in resolved.items():
            if v not in public["choices"][k]:
                raise ValueError("Missing or invalid final rating")
            if k not in pending(a[h], b[h]) and v != a[h][k]:
                raise ValueError("Agreed field changed")
        final[h] = dict(resolved)
    return final


def report(stats, public):
    n = stats["items"]
    lines = [
        "# Independent review agreement",
        "",
        f'Both reviewers completed the same {n} unique answers across {stats["questions"]} questions. The blinded IDs and display order differed. Each answer was matched to its question, evidence and text before comparison. Identical outputs shared between strategies count once.',
        "",
        f'**{stats["fully_resolved"]} of {n} answers** have all four ratings settled. The remaining **{stats["pending_items"]} answers** require {stats["pending_fields"]} judgments. The reviewers agreed on {stats["matches"]}/{stats["comparisons"]} individual ratings ({stats["matches"]/stats["comparisons"]:.2%}). There were {stats["unsure"]} unsure ratings.',
        "",
        "| Dimension | Matched | Agreement | Cohen’s κ | To resolve |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, f in stats["fields"].items():
        kappa = "Undefined" if f["kappa"] is None else f'{f["kappa"]:.3f}'
        lines.append(
            f'| {NAMES[k]} | {f["matches"]}/{n} | {f["agreement"]:.2%} | {kappa} | {f["pending"]} |'
        )
    lines.extend(
        [
            "",
            "Cohen’s κ is unweighted and computed separately for each dimension. Expected agreement uses the two reviewers’ label frequencies. The pooled percentage is descriptive. The dimensions and answers to the same question are related. These results measure agreement before adjudication on this selected review set. They do not estimate the accuracy of the revision policy.",
            "",
            "## Direction of disagreements",
            "",
            "| Dimension | Reviewer A | Reviewer B | Count |",
            "|---|---|---|---:|",
        ]
    )
    for k in NAMES:
        pairs = Counter(
            (r["review_a"][k], r["review_b"][k])
            for r in public["items"]
            if k in r["pending"]
        )
        for (x, y), n in pairs.most_common():
            lines.append(f"| {NAMES[k]} | {x} | {y} | {n} |")
    lines.extend(
        [
            "",
            "## Adjudication",
            "",
            "Open the [offline adjudication form](Adjudicator.html). Each entry shows the exact question, evidence and response. Only the disputed fields need decisions. The other ratings are locked. Use the rating definitions in the form and evaluate each version separately. Save a draft to resume later or export **revision-resolved.json** when complete.",
            "",
            "[Disagreement index](disagreements.csv) · [Agreement and full cross-tabulations](agreement.json)",
            "",
            "The original reviews, notes and prior experiment outputs remain unchanged. No disputed rating has been resolved automatically.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate",
        type=Path,
        help="Check an exported resolution file without evaluating policy performance.",
    )
    args = parser.parse_args()
    hashes = {str(p): digest(p) for p in PATHS}
    stats, public, labels, path = paired()
    hashes[str(path)] = digest(path)
    if args.validate:
        check(load(DEST / "checksums.json"))
        final = validate(load(args.validate), public, labels)
        print("Validated", len(final), "answers. No files modified.")
        return
    template = REPO / "revision_adjudicate.html"
    hashes.update(
        {
            str(p): digest(p)
            for p in (
                REVIEW / "checksums.json",
                REVIEW / "private_key.json",
                template,
                Path(__file__),
            )
        }
    )
    html = template.read_text().replace(
        "__DATA__", json.dumps(public, ensure_ascii=True).replace("<", "\\u003c")
    )
    with TemporaryDirectory(dir=REVIEW) as tmp:
        out = Path(tmp)
        save(out / "agreement.json", stats)
        (out / "report.md").write_text(report(stats, public))
        (out / "Adjudicator.html").write_text(html)
        with (out / "disagreements.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "dimension", "review_a", "review_b", "question"])
            for j, r in enumerate(public["items"], 1):
                for k in r["pending"]:
                    w.writerow(
                        [j, NAMES[k], r["review_a"][k], r["review_b"][k], r["question"]]
                    )
        hashes.update({str(DEST / p.name): digest(p) for p in sorted(out.iterdir())})
        save(out / "checksums.json", hashes)
        if DEST.exists():
            if load(DEST / "checksums.json") != hashes:
                raise FileExistsError(
                    "Existing adjudication differs. Preserve the previous packet."
                )
        else:
            out.rename(DEST)
    check(hashes)
    verify()
    print(DEST, stats["pending_items"], "items", stats["pending_fields"], "fields")


if __name__ == "__main__":
    main()
