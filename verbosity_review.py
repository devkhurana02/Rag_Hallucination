"""Verify independent reviewer exports. Never replace raw reviewer judgments."""

import json, sys
from collections import Counter
from pathlib import Path
from verbosity_generate import ROOT, digest


def decode(export, slot, keymap, responses):
    mapping = keymap[slot]
    if export["run"] != mapping["run"]:
        raise ValueError(f"Wrong run or reviewer. Expected {slot}")
    if Counter(r["source_id"] for r in export["records"]) != Counter(
        mapping["keys"].keys()
    ):
        raise ValueError("Missing or duplicate review IDs")
    results = {}
    for r in export["records"]:
        key = tuple(mapping["keys"][r["source_id"]])
        text = responses[key]
        if r["label"] not in ("Supported", "Unsupported", "Unsure", "Refusal"):
            raise ValueError("Unfinished item " + r["source_id"])
        if bool(r["spans"]) != (r["label"] == "Unsupported"):
            raise ValueError("Check label and spans for " + r["source_id"])
        end = 0
        for span in sorted(r["spans"], key=lambda x: x["start"]):
            a, b = span["start"], span["end"]
            if (
                not end <= a < b <= len(text)
                or text[a:b] != span["text"]
                or not span["text"].strip()
            ):
                raise ValueError("Offset mismatch for " + r["source_id"])
            end = b
        results[key] = r
    return results


def compare(a, b):
    if set(a) != set(b) or not a:
        raise ValueError("Unpaired items")
    n = len(a)
    labels = ["Supported", "Unsupported", "Refusal", "Unsure"]
    counts = [Counter(r["label"] for r in rows.values()) for rows in [a, b]]
    observed = sum(a[k]["label"] == b[k]["label"] for k in a) / n
    expected = sum(counts[0][t] * counts[1][t] for t in labels) / (n * n)

    def chars(row):
        return {i for span in row["spans"] for i in range(span["start"], span["end"])}

    overlap = total = 0
    pending = []
    for key in a:
        x, y = chars(a[key]), chars(b[key])
        overlap += len(x & y)
        total += len(x) + len(y)
        if a[key]["label"] != b[key]["label"] or a[key]["label"] == "Unsure" or x != y:
            pending.append([a[key]["source_id"], b[key]["source_id"]])
    return dict(
        n=n,
        verdict_counts=counts,
        raw_agreement=observed,
        kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
        character_micro_f1=2 * overlap / total if total else None,
        needs_adjudication=pending,
    )


if __name__ == "__main__":
    mapping = json.loads((ROOT / "private_key.json").read_text())
    raw = json.loads((ROOT / "responses.json").read_text())
    responses = {(r["id"], r["model"], r["style"]): r["response"] for r in raw}
    if len(sys.argv) != 3:
        sys.exit("Supply reviewer A then reviewer B JSON.")
    reviews = [
        decode(json.loads(Path(path).read_text()), slot, mapping, responses)
        for slot, path in zip("AB", sys.argv[1:])
    ]
    print(json.dumps(compare(*reviews), indent=2))
