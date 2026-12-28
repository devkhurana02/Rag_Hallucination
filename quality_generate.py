"""Run the archived detailed generation settings with a fresh destination."""

import sys
from quality_common import ROOT, OUT, guard, load, lock, N, text_hash, save
import verbosity_generate as gen


def generate(name):
    guard()
    target = ROOT / (name + ".json")
    if target.exists():
        raise FileExistsError(target)
    import stream_mistral
    from confirm_stream import Ranges

    # The stream loader uses the original tokenizer directory and checks the entire checkpoint.
    stream_mistral.Stream = Ranges
    gen.ROOT = ROOT
    gen.LENGTHS = {"detailed": gen.LENGTHS["detailed"]}
    gen.main(name, stream_mistral.loader if name == "mistral" else None)
    folder = ROOT / name
    batch = sorted(folder.glob("batch_*.json"))
    rows = [r for p in batch for r in load(p)]
    src = load(ROOT / "sources.json")
    if len(rows) != N:
        raise ValueError("Missing responses")
    for s, r in zip(src, rows, strict=True):
        if (
            (
                s["id"],
                name,
                "detailed",
                s["evidence_hash"],
                text_hash(gen.prompt(s, "detailed")),
            )
            != (r["id"], r["model"], r["style"], r["evidence_hash"], r["prompt_hash"])
            or not r["response"].strip()
            or "<think>" in r["response"]
        ):
            raise ValueError("Misaligned or empty generation")
        r.update(
            words=len(r["response"].split()), response_hash=text_hash(r["response"])
        )
    guard()
    save(target, rows)
    lock(name, [target, folder / "config.json", *batch])


if __name__ == "__main__":
    generate(sys.argv[1])
