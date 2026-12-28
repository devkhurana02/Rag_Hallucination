"""Protect pre-existing research and freeze the plan before inference."""

from pathlib import Path
from hhem_predict import check, digest, save, load

OUT = Path("reports/claim_revision")
REPO = Path(__file__).resolve().parent


def snapshot():
    files = list(Path().glob("*.py")) + [
        Path("data/train.jsonl"),
        Path("data/test.jsonl"),
    ]
    for base in [
        "reports",
        "data/shift",
        "data/verbosity",
        "data/calibration400",
        "data/confirm400",
    ]:
        files += [
            p
            for p in Path(base).rglob("*")
            if p.is_file() and not p.name.startswith(".") and OUT not in p.parents
        ]
    for base in ["configs", "experiments/hhem", "tests"]:
        files += [
            p
            for p in (REPO / base).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and not p.name.startswith(("test_revision", "."))
        ]
    files.extend(p for p in REPO.glob("*.py") if not p.name.startswith("revision_"))
    refs = load("reports/length_aware/evaluation/checksums.json")
    files.extend(
        Path(p)
        for p in refs
        if Path(p).name in ["review-A.json", "review-B.json"] and Path(p).exists()
    )
    OUT.mkdir(parents=True, exist_ok=False)
    plan = OUT / "protocol.md"
    plan.write_bytes((REPO / "experiments/revision/protocol.md").read_bytes())
    manifest = {str(p): digest(p) for p in sorted(files)}
    check(manifest)
    save(OUT / "original_hashes.json", manifest)
    save(
        OUT / "plan.json",
        {
            str(plan): digest(plan),
            str(OUT / "original_hashes.json"): digest(OUT / "original_hashes.json"),
        },
    )
    print(len(manifest), "pre-existing files checked")


def verify():
    check(load(OUT / "plan.json"))
    check(load(OUT / "original_hashes.json"))


if __name__ == "__main__":
    snapshot()
