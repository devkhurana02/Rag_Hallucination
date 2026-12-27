"""Blind inference. No review files or targets are consumed."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from benchmark import MODEL, REV, infer, score
from prepare import read

INPUT = Path("data/shift/answers.jsonl")
OUTPUT = Path("reports/shift_predictions.jsonl")
META = Path("reports/shift_inference.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    generation = json.loads(Path("reports/generation.json").read_text())
    if digest(INPUT) != generation["answers_sha256"]:
        raise ValueError("Generated answers changed")
    rows = list(read(INPUT))
    manifest = json.loads(Path("reports/shift_manifest.json").read_text())
    if len(rows) != 250 or len({r["source_id"] for r in rows}) != 250:
        raise ValueError("Expected 250 unique sources")
    for r, entry in zip(rows, manifest, strict=True):
        if any(r[k] != v for k, v in entry.items()) or any(
            r[k] != generation[k] for k in ("model", "revision")
        ):
            raise ValueError("Input provenance mismatch")
    return rows


def verify(path):
    rows = inputs()
    results = list(read(path))
    for r, p in zip(rows, results, strict=True):
        if any(p[k] != r[k] for k in ("source_id", "role", "model", "split")):
            raise ValueError("Mismatched source")
        if "target" in p or "labels" in p:
            raise ValueError("Unexpected human label")
        value, spans = score(p["tokens"], p["offsets"], r["response"])
        if (value, spans, int(bool(spans))) != (p["score"], p["spans"], p["predicted"]):
            raise ValueError("Inconsistent scores")
        if any(not 0 <= a <= b <= len(r["response"]) for a,b in p["offsets"]):
            raise ValueError("Invalid character offset")
    return dict(answers=len(results), unique_sources=len({p["source_id"] for p in results}),
                roles={role:sum(r["role"] == role for r in results)
                       for role in ("calibration", "evaluation")},
                max_input_tokens=max(p["input_length"] for p in results),
                answers_sha256=digest(INPUT), predictions_sha256=digest(path))


def run():
    from huggingface_hub import snapshot_download
    from lettucedetect.models.inference import HallucinationDetector
    rows = inputs()
    path = snapshot_download(MODEL, revision=REV, local_files_only=True)
    detector = HallucinationDetector(method="transformer", model_path=path, device="mps")
    tmp = OUTPUT.with_suffix(".partial")
    with tmp.open("w") as stream:
        for i, row in enumerate(rows, 1):
            result, tokens, offsets = infer(detector, row)
            result.update(role=row["role"], split=row["split"], tokens=tokens, offsets=offsets)
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            if i % 25 == 0:
                print(i, flush=True)
    meta = verify(tmp)
    meta.update(detector=MODEL, revision=REV, device="mps", lettucedetect=version("lettucedetect"),
                generator=rows[0]["model"], generator_revision=rows[0]["revision"],
                max_length=detector.detector.max_length)
    tmp.replace(OUTPUT)
    META.write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    run()
