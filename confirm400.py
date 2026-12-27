"""Freeze development parameters and independently checkpoint generation."""

from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import json, sys
import verbosity_generate as gen

ROOT = Path("data/confirm400")
OUT = Path("reports/confirm400")
DEV = Path("reports/calibration400/development")
ARCHIVE = ROOT / "train-v1.1.json"
LOCK = ROOT / "frozen"
SOURCE = ROOT / "sources.json"
MANIFEST = ROOT / "manifest.json"


def load(p):
    return json.loads(p.read_text())


def checksum(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p, v):
    with p.open("x") as f:
        json.dump(v, f, indent=2, allow_nan=False)


def verify(files):
    for p, h in files.items():
        if checksum(Path(p)) != h:
            raise ValueError(f"Changed input {p}")


def freeze():
    from calibration400 import evaluate

    verify(load(DEV / "provenance.json"))
    models = load(DEV / "models.json")
    if json.loads(json.dumps(evaluate(load(DEV / "held_out.json"))[1])) != models:
        raise ValueError("Development replay differs")
    LOCK.mkdir()
    files = [
        DEV / "models.json",
        DEV / "provenance.json",
        DEV / "held_out.json",
        Path("calibration400.py"),
        Path("verbosity_generate.py"),
        Path("stream_mistral.py"),
        Path("benchmark.py"),
        Path("data/calibration400/detector/inference.json"),
        Path("confirm_sources.py"),
        Path("data/verbosity/sources.json"),
        Path("data/calibration400/sources.json"),
        Path("data/train.jsonl"),
        Path("data/test.jsonl"),
    ]
    for p in files[:4]:
        dest = LOCK / p.name
        dest.write_bytes(p.read_bytes())
        dest.chmod(0o444)
    plan = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        models=gen.MODELS,
        primary="Paired Brier difference, combined minus score, by article with 5000 bootstrap draws, seed 42.",
        secondary="Length and generator comparators, F1 at 0.5, ten-bin ECE, error and release rates overall and by assigned style and actual generator-length band.",
        budgets=[10, 15, 20, 25],
        rules=["global", "subgroup"],
        null_rule="abstain",
        minimum_decisions=10,
        minimum_releases=5,
        minimum_release_fraction=0.1,
        short_max_words=25,
        exclusions="Only pure refusals excluded from binary metrics. Report refusal counts. Retain missed length targets and capped outputs.",
        hashes={str(p): checksum(p) for p in files + list(LOCK.iterdir())},
    )
    write(LOCK / "protocol.json", plan)
    (LOCK / "protocol.json").chmod(0o444)
    print(
        "Verified four development fits and all threshold tables",
        checksum(LOCK / "models.json"),
    )


def check():
    verify(load(LOCK / "protocol.json")["hashes"])
    verify(load(MANIFEST)["hashes"])


def generate(name):
    from stream_mistral import loader

    check()
    gen.ROOT = ROOT
    gen.main(name, loader if name == "mistral" else None)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        generate(sys.argv[1])
