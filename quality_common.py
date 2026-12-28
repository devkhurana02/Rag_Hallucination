"""Paths and file integrity checks for a new, isolated run."""

from pathlib import Path
from hhem_predict import save, load, check, digest, lines, text_hash

ROOT = Path("data/quality")
OUT = Path("reports/quality")
REPO = Path(__file__).resolve().parent
STUDY = OUT / "study.json"
N = 100


def guard():
    check(load(STUDY)["hashes"])
    check(load(OUT / "prior.json"))


def lock(name, files):
    save(OUT / (name + ".lock.json"), {str(p): digest(p) for p in [STUDY, *files]})


def verify_stage(name):
    check(load(OUT / (name + ".lock.json")))
