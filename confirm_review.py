"""Build and verify independent confirmatory packets without reading any labels."""

import sys
from confirm400 import (
    ROOT,
    OUT,
    ARCHIVE,
    LOCK,
    SOURCE,
    MANIFEST,
    Path,
    load,
    write,
    check,
    checksum,
    verify,
)
from verbosity_package import package
from verify_packets import verify as verify_packets
from verbosity_review import decode, compare

INDEX = OUT / "checksums.json"


def prepare():
    from confirm_sources import select

    check()
    if INDEX.exists():
        verify(load(INDEX))
        verify_packets(ROOT, OUT, 100)
        return
    if select() != load(SOURCE):
        raise ValueError("Different selection")
    for model, size in [("qwen", 4), ("mistral", 2)]:
        cfg = load(ROOT / model / "config.json")
        assert (cfg["batch_size"], cfg["seed"], cfg["thinking"]) == (
            size,
            42,
            False if model == "qwen" else None,
        )
        for i in range(0, 200, size):
            batch = load(ROOT / model / f"batch_{i:03}.json")
            assert len(batch) == size and all(
                0 < r["output_tokens"] <= 256
                and r["at_limit"] == (r["output_tokens"] == 256)
                for r in batch
            )
    package(ROOT, OUT, 100, "confirm400", archive=ARCHIVE)
    paths = [
        ROOT / "responses.json",
        ROOT / "private_key.json",
        MANIFEST,
        OUT / "generation_summary.json",
        LOCK / "protocol.json",
        LOCK / "models.json",
        SOURCE,
    ]
    for slot in "AB":
        path = OUT / f"Reviewer_{slot}.html"
        html = (
            path.read_text()
            .replace("Evidence review · ", "Confirmatory review · ")
            .replace(
                "Grounding review · Evidence study", f"Confirmatory review · {slot}"
            )
        )
        html = html.replace(
            f"a.download='confirm400-{slot}.json'",
            f"a.download=records.every(done)?'confirm400-{slot}.json':'confirm400-{slot}-progress.json'",
        )
        html = html.replace(
            "Export includes incomplete records.",
            "Partial exports include incomplete records and have a progress suffix. Return only the final export at 400/400.",
        )
        html = html.replace(
            "Export after each 100-item block.",
            "Export at breaks. Resume using your latest saved JSON. Return the final export at 400/400.",
        )
        assert f"confirm400-{slot}-progress.json" in html
        path.write_text(html)
        paths.append(path)
    verify_packets(ROOT, OUT, 100)
    assert load(OUT / "generation_summary.json")["source_archive"] == checksum(ARCHIVE)
    check()
    write(INDEX, {str(p): checksum(p) for p in paths})


def agreement(paths):
    check()
    verify(load(INDEX))
    mapping = load(ROOT / "private_key.json")
    answers = {
        (r["id"], r["model"], r["style"]): r["response"]
        for r in load(ROOT / "responses.json")
    }
    a, b = [
        decode(load(p), slot, mapping, answers)
        for p, slot in zip(paths, "AB", strict=True)
    ]
    if set(a) != set(answers) or set(b) != set(answers):
        raise ValueError("Incomplete review")
    return compare(a, b)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare()
    else:
        print(agreement(list(map(Path, sys.argv[1:]))))
