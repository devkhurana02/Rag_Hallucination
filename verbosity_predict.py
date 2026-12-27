"""Independent inference, using only generated outputs and source evidence."""

from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from benchmark import MODEL, REV, infer, score
from predict_shift import digest, read
from verbosity_generate import ROOT, MODELS, LENGTHS, prompt, digest as text_hash

OUT = ROOT / "detector"
RAW = OUT / "predictions.jsonl"
META = OUT / "inference.json"
GEN = Path("reports/verbosity/generation_summary.json")
ARMS = [(m, s) for m in MODELS for s in LENGTHS]


def inputs(root=ROOT, gen=GEN, size=32):
    info = json.loads(gen.read_text())
    for name, k in [("sources", "source_manifest"), ("responses", "answers")]:
        if digest(root / (name + ".json")) != info[k]:
            raise ValueError("Changed " + name)
    sources = {r["id"]: r for r in json.loads((root / "sources.json").read_text())}
    rows = {}
    for a in json.loads((root / "responses.json").read_text()):
        i, m, s = a["id"], a["model"], a["style"]
        src = sources[i]
        if (
            (i, m, s) in rows
            or list(MODELS[m]) != info["models"][m]
            or not a["response"].strip()
        ):
            raise ValueError("Invalid response")
        for text, k in [
            (src["context"], "evidence_hash"),
            (a["response"], "response_hash"),
            (prompt(src, s), "prompt_hash"),
        ]:
            if text_hash(text) != a[k]:
                raise ValueError(k)
        rows[i, m, s] = dict(
            a, source_id=i, question=src["question"], context=src["context"]
        )
    if len(sources) != size or set(rows) != {(i, m, s) for i in sources for m, s in ARMS}:
        raise ValueError("Incomplete design")
    return rows


def verify(path=RAW, root=ROOT, gen=GEN, size=32):
    rows = inputs(root, gen, size)
    seen = {}
    for p in read(path):
        key = (p["source_id"], p["model"], p["style"])
        r = rows[key]
        if key in seen or set(p).intersection(
            ("target", "labels", "verdict", "reviewer")
        ):
            raise ValueError("Duplicate or labeled row")
        if any(p[k] != r[k] for k in ("response_hash", "prompt_hash", "evidence_hash")):
            raise ValueError("Misaligned predictions")
        if any(not 0 <= a <= b <= len(r["response"]) for a, b in p["offsets"]):
            raise ValueError("Invalid offsets")
        value, spans = score(p["tokens"], p["offsets"], r["response"])
        if (value, spans, int(bool(spans))) != (p["score"], p["spans"], p["predicted"]):
            raise ValueError("Score mismatch")
        seen[key] = p
    if rows.keys() != seen.keys():
        raise ValueError("Incomplete predictions")
    return seen


def run(root=ROOT, gen=GEN, size=32):
    from huggingface_hub import snapshot_download
    from lettucedetect.models.inference import HallucinationDetector

    rows = inputs(root, gen, size)
    out = root / "detector"
    raw, meta_path = out / RAW.name, out / META.name
    out.mkdir(exist_ok=True)
    if raw.exists() or meta_path.exists():
        raise FileExistsError("Preserve existing raw run")
    model = snapshot_download(MODEL, revision=REV, local_files_only=True)
    detector = HallucinationDetector(
        method="transformer", model_path=model, device="mps"
    )
    temp = out / "predictions.partial"
    with temp.open("w") as f:
        for n, row in enumerate(rows.values(), 1):
            result, tokens, offsets = infer(detector, row)
            result.update(
                tokens=tokens,
                offsets=offsets,
                **{
                    k: row[k]
                    for k in ("style", "response_hash", "prompt_hash", "evidence_hash")
                }
            )
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            if n % size == 0:
                print(n, flush=True)
    seen = verify(temp, root, gen, size)
    meta = dict(
        detector=MODEL,
        revision=REV,
        lettucedetect=version("lettucedetect"),
        device="mps",
        max_length=detector.detector.max_length,
        max_input=max(p["input_length"] for p in seen.values()),
        counts=Counter(m + "_" + s for _, m, s in seen),
        n=len(seen),
        raw_sha256=digest(temp),
        generation_sha256=digest(gen),
    )
    temp.replace(raw)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    run()
