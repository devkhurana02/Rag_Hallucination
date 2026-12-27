"""Controlled evidence-quote perturbation. Diagnostic only, no new gold labels."""

import json
import re
from pathlib import Path
from benchmark import MODEL, REV, infer
from length_study import INPUT, OUT, read, guard

PROBE = OUT / "quote_probe.jsonl"


def extend(answer, context):
    # Exactly 100 whitespace-delimited words. A partial excerpt is marked explicitly.
    words = re.sub(r"passage [123]:", " ", context).split()
    n = 100 - len(answer.split()) - 2
    if not 0 < n <= len(words):
        raise ValueError(n)
    text = answer + "\n\nEvidence excerpt: “" + " ".join(words[:n]) + "…”"
    assert len(text.split()) == 100
    return text


def run():
    from huggingface_hub import snapshot_download
    from lettucedetect.models.inference import HallucinationDetector

    guard()
    path = snapshot_download(MODEL, revision=REV, local_files_only=True)
    engine = HallucinationDetector(method="transformer", model_path=path, device="mps")
    keys = {
        r["source_id"]
        for r in read(Path("reports/shift_final/decisions.jsonl"))
        if "target" in r
    }
    done = {r["source_id"] for r in read(PROBE)} if PROBE.exists() else set()
    with PROBE.open("a") as out:
        for r, old in zip(
            read(INPUT), read(Path("reports/shift_predictions.jsonl")), strict=True
        ):
            key = r["source_id"]
            if key not in keys or key in done:
                continue
            assert key == old["source_id"]
            text = extend(r["response"], r["context"])
            res, tokens, offsets = infer(engine, dict(r, response=text))
            n = len(old["offsets"])
            assert [list(v) for v in offsets[:n]] == old["offsets"], key
            probs = [t["prob"] for t, (a, b) in zip(tokens, offsets) if b > a]
            prefix = [t["prob"] for t, (a, b) in zip(tokens[:n], offsets[:n]) if b > a]
            assert max(probs) == res["score"]
            print(
                json.dumps(dict(source_id=key, text=text, prefix=prefix, probs=probs)),
                file=out,
                flush=True,
            )
            done.add(key)
            if len(done) % 25 == 0:
                print(len(done), flush=True)
    assert len(done) == 136
    guard()


if __name__ == "__main__":
    run()
