"""Snapshot the original study files before a new detector comparison.

Run in a fresh copy of the full private research workspace. The checkpoint,
download cache and any already-recorded output directories are excluded.
"""

from pathlib import Path
from hhem_predict import OUT, check, digest, save


def snapshot():
    if OUT.exists():
        raise FileExistsError(f"Use a fresh archive copy. Existing results at {OUT}")
    plan = Path(__file__).parent / "experiments/hhem/protocol.md"
    files = list(Path().glob("*.py"))
    for base in [
        "reports",
        "data/shift",
        "data/verbosity",
        "data/calibration400",
        "data/confirm400",
    ]:
        files.extend(
            p
            for p in Path(base).rglob("*")
            if p.is_file() and not p.name.startswith(".") and OUT not in p.parents
        )
    files += [Path("data/train.jsonl"), Path("data/test.jsonl")]
    manifest = {str(f): digest(f) for f in sorted(files)}
    OUT.mkdir(parents=True)
    dest = OUT / "protocol.md"
    dest.write_bytes(plan.read_bytes())
    manifest[str(dest)] = digest(dest)
    save(OUT / "original_hashes.json", dict(sorted(manifest.items())))
    check(manifest)


if __name__ == "__main__":
    snapshot()
