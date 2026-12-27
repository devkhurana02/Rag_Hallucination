"""Prepare official RAGTruth QA records without reshuffling."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path("data/raw/dataset")


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def qa_rows(sources, responses):
    groups = {}
    seen = set()
    for row in responses:
        key = row["source_id"]
        source = sources[key]
        if source["task_type"] != "QA":
            continue
        info = source["source_info"]
        split = row["split"]
        if split not in ("train", "test") or groups.setdefault(key, split) != split:
            raise ValueError(f"Invalid or overlapping split for {key}")
        if row["id"] in seen:
            raise ValueError("Duplicate response")
        seen.add(row["id"])
        valid = all(row["response"][s["start"]:s["end"]] == s["text"]
                    for s in row["labels"])
        yield dict(row, question=info["question"], context=info["passages"],
                   span_alignment=valid, target=int(bool(row["labels"])))


if __name__ == "__main__":
    sources = {r["source_id"]: r for r in read(ROOT / "source_info.jsonl")}
    rows = list(qa_rows(sources, read(ROOT / "response.jsonl")))
    summary = {}
    for split in ("train", "test"):
        subset = [r for r in rows if r["split"] == split]
        if not subset:
            raise ValueError(f"No QA records for {split}")
        summary[split] = dict(responses=len(subset),
                             sources=len({r["source_id"] for r in subset}),
                             models=Counter(r["model"] for r in subset),
                             misaligned=sum(not r["span_alignment"] for r in subset))
        with Path(f"data/{split}.jsonl").open("w") as out:
            for row in subset:
                print(json.dumps(row, ensure_ascii=False), file=out)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/audit.json").write_text(json.dumps(summary, indent=2))
    print(summary)
