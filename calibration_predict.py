"""Independent inference and verification for the 400-answer development cohort."""

from pathlib import Path
import json
from verbosity_predict import run, verify, inputs, digest, MODEL, REV

ROOT = Path("data/calibration400")
REPORT = Path("reports/calibration400")
GEN = REPORT / "generation_summary.json"
OUT = ROOT / "detector"
RAW = OUT / "predictions.jsonl"
META = OUT / "inference.json"
LOCK = OUT / "freeze.json"


def validate_sources():
    for name, checksum in json.loads((REPORT / "checksums.json").read_text()).items():
        if digest(Path(name)) != checksum:
            raise ValueError(f"Changed review material {name}")
    return inputs(ROOT, GEN, 100)


def hashes():
    return {str(p): digest(p) for p in (RAW, META, GEN, REPORT / "checksums.json")}


def frozen():
    if hashes() != json.loads(LOCK.read_text()):
        raise ValueError("Detector archive changed")
    validate_sources()
    meta = json.loads(META.read_text())
    if (
        meta["detector"],
        meta["revision"],
        meta["raw_sha256"],
        meta["generation_sha256"],
    ) != (MODEL, REV, digest(RAW), digest(GEN)):
        raise ValueError("Inference provenance mismatch")
    return verify(RAW, ROOT, GEN, 100)


if __name__ == "__main__":
    validate_sources()
    if LOCK.exists():
        raise FileExistsError(LOCK)
    run(ROOT, GEN, 100)
    with LOCK.open("x") as f:
        json.dump(hashes(), f, indent=2)
    print("Verified", len(frozen()))
