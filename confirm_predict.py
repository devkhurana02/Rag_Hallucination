"""Independent confirmatory inference after receipt of human exports."""

from confirm400 import (
    ROOT,
    OUT,
    LOCK,
    MANIFEST,
    checksum,
    check,
    load,
    verify,
    write,
    Path,
    datetime,
    timezone,
)
from verbosity_predict import run, verify as validate_raw, MODEL, REV

GEN = OUT / "generation_summary.json"
DETECT = ROOT / "detector"
RAW = DETECT / "predictions.jsonl"
META = DETECT / "inference.json"
FREEZE = DETECT / "freeze.json"


def validate():
    check()
    verify(load(OUT / "checksums.json"))
    prior = load(Path("data/calibration400/detector/inference.json"))
    if (MODEL, REV) != (prior["detector"], prior["revision"]):
        raise ValueError("Unexpected checkpoint")


def frozen():
    validate()
    verify(load(FREEZE)["hashes"])
    m = load(META)
    if (m["detector"], m["revision"], m["raw_sha256"], m["generation_sha256"]) != (
        MODEL,
        REV,
        checksum(RAW),
        checksum(GEN),
    ):
        raise ValueError("Prediction archive mismatch")
    return validate_raw(RAW, ROOT, GEN, 100)


if __name__ == "__main__":
    validate()
    if not FREEZE.exists():
        run(ROOT, GEN, 100)
        files = [
            RAW,
            META,
            GEN,
            MANIFEST,
            OUT / "checksums.json",
            LOCK / "protocol.json",
            LOCK / "models.json",
            Path("verbosity_predict.py"),
            Path(__file__),
        ]
        write(
            FREEZE,
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                timing="After receipt and agreement analysis of human exports. Inference does not read exports.",
                hashes={str(p): checksum(p) for p in files},
            ),
        )
        for p in (RAW, META, FREEZE):
            p.chmod(0o444)
    print("Verified", len(frozen()))
