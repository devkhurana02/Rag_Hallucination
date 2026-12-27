"""Audit and blind the outputs. Never modify completed human annotations."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from generate_shift import CONFIG, MODEL, REV, OUT, inputs, read


def package():
    expected, counts = inputs()
    meta = json.loads((OUT/"run.json").read_text())
    assert meta["train_generators"] == counts
    assert all(meta[k] == v for k,v in CONFIG.items())
    assert meta["inputs_sha256"] == sha256(json.dumps(expected).encode()).hexdigest()
    rows = [r for p in sorted(OUT.glob("batch_*.jsonl")) for r in read(p)]
    for row, source in zip(rows, expected, strict=True):
        assert all(row[k] == v for k,v in source.items())
        assert row["model"] == MODEL and row["revision"] == REV
        assert row["response"].strip() and 0 < row["output_tokens"] <= CONFIG["max_tokens"]
        assert not any(t in row["response"] for t in ("<think>", "</think>", "<|im_end|>"))
    output = OUT/"answers.jsonl"
    output.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    fingerprint = sha256(output.read_bytes()).hexdigest()
    summary = dict(meta, answers_sha256=fingerprint, answers=len(rows),
                   roles=Counter(r["role"] for r in rows),
                   max_output_tokens=max(r["output_tokens"] for r in rows),
                   at_limit=[r["source_id"] for r in rows if r["at_limit"]],
                   exact_refusal=sum(r["response"].strip()=="Unable to answer based on given passages." for r in rows))
    Path("reports/generation.json").write_text(json.dumps(summary, indent=2))
    blind = [{k:r[k] for k in ("source_id","question","context","response")} for r in rows]
    blind.sort(key=lambda r: sha256(("review1"+r["source_id"]).encode()).digest())
    template = Path("review.template.html").read_text()
    html = template.replace("RUN_HASH", fingerprint).replace("REVIEW_DATA",json.dumps(blind).replace("<","\\u003c"))
    Path("reports/review.html").write_text(html)
    print(summary)


if __name__ == "__main__":
    package()
