"""Reconstruct original QA token scores in isolation, checking the archived maxima."""

from pathlib import Path
import json
from benchmark import infer, MODEL, REV
from prepare import read

OUT = Path("reports/length_study")
CACHE = OUT / "original.jsonl"


def main():
    from huggingface_hub import snapshot_download
    from lettucedetect.models.inference import HallucinationDetector

    path = snapshot_download(MODEL, revision=REV, local_files_only=True)
    detector = HallucinationDetector(
        method="transformer", model_path=path, device="mps"
    )
    keys = {
        r["source_id"]
        for r in read(Path("reports/shift_final/decisions.jsonl"))
        if "target" in r
    }
    done = {r["id"] for r in read(CACHE)} if CACHE.exists() else set()
    with CACHE.open("a") as f:
        for r, p in zip(
            read(Path("data/test.jsonl")),
            read(Path("reports/test_predictions.jsonl")),
            strict=True,
        ):
            assert r["id"] == p["id"]
            if r["source_id"] not in keys or r["id"] in done:
                continue
            res, tokens, offsets = infer(detector, r)
            probs = [t["prob"] for t, (a, b) in zip(tokens, offsets) if a < b]
            assert max(probs) == res["score"] and res["predicted"] == p["predicted"]
            print(
                json.dumps(dict(id=r["id"], source_id=r["source_id"], probs=probs)),
                file=f,
                flush=True,
            )
            done.add(r["id"])
            if len(done) % 100 == 0:
                print(len(done), flush=True)
    assert len(done) == 816


if __name__ == "__main__":
    main()
