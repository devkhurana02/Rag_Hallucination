"""Check an exported review against the exact generated answers."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from generate_shift import OUT, read


def validate(review, answers):
    rows = {r["source_id"]: r for r in read(answers)}
    if review["run"] != "grounding-"+sha256(answers.read_bytes()).hexdigest():
        raise ValueError("Wrong generation run")
    records = review["records"]
    if len(records) != len(rows) or {r["source_id"] for r in records} != set(rows):
        raise ValueError("Incomplete or duplicate source IDs")
    counts = Counter()
    for r in records:
        key = r["source_id"]
        text = rows[key]["response"]
        label = r["label"]
        if label not in ("Supported", "Unsupported", "Refusal", "Unsure", ""):
            raise ValueError(f"Unknown verdict for {key}")
        if (label == "Unsupported") != bool(r["spans"]):
            raise ValueError(f"Span/label mismatch for {key}")
        end = 0
        for span in sorted(r["spans"], key=lambda s:s["start"]):
            a,b = span["start"], span["end"]
            if not end <= a < b <= len(text) or not text[a:b].strip() or text[a:b] != span["text"]:
                raise ValueError(f"Invalid or overlapping span for {key}")
            end = b
        counts[label or "Pending"] += 1
    return counts


if __name__ == "__main__":
    result = validate(json.loads(Path(sys.argv[1]).read_text()), OUT/"answers.jsonl")
    print(dict(result))
    if result["Pending"] or result["Unsure"]:
        sys.exit("Needs completion or adjudication.")
