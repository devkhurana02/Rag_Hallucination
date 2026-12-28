"""Offline sentence verification with no labels, thresholds or arm effects."""

from collections import Counter
import json, re, sys, time
from hhem_predict import (
    PROMPT,
    RAW,
    LOCK,
    REV,
    detector,
    predict,
    examples,
    verify,
    text_hash,
    digest,
    check,
    lines,
    load,
    save,
    SIZES,
)
from revision_snapshot import OUT, verify as protect

BOUNDARY = re.compile(r"""[.!?]+["'”’)]*(?=\s+(?:[A-Z0-9"“'‘(*-]))""")
ABBREV = re.compile(
    r"(?:\b[A-Z]|\bMr|\bMs|\bMrs|\bDr|\bSt|\bJr|\bSr|\bProf|\bet al|\bvs|\be\.g|\bi\.e|\bNo|\bInc|\bMt|\bGen)\.$"
)
CLAUSE = re.compile(
    r";\s+|,\s+(?=(?:which|who|where|while|because|but|as|and|leading|making|resulting|allowing|providing|ensuring|suggesting|including|indicating)\b)|\s+(?=(?:because|whereas|although)\b)"
)


def sentences(text):
    start = len(text) - len(text.lstrip())
    for m in BOUNDARY.finditer(text):
        end = m.end()
        if ABBREV.search(text[start:end]) or re.fullmatch(r"\d+\.", text[start:end]):
            continue
        if end > start:
            yield start, end
        start = end + len(text[end:]) - len(text[end:].lstrip())
    end = len(text.rstrip())
    if start < end:
        yield start, end


def clauses(text, a, b):
    # Assign punctuation to the preceding clause. No token is silently skipped.
    for m in CLAUSE.finditer(text, a, b):
        yield a, m.end()
        a = m.end()
    if a < b:
        yield a, b


def prompt(context, answer):
    return PROMPT.format(text1=context, text2=answer)


def cache():
    check(load(LOCK)["hashes"])
    return {r["sha256"]: r for r in verify(RAW).values()}


def score_unique(pairs, prior, name, device="mps", batch=8):
    """Only reuse exact prompt hashes. Verify partial results before resuming."""
    dest = OUT / (name + ".jsonl")
    tmp = OUT / (name + ".partial")
    lock = OUT / (name + ".lock.json")
    if dest.exists() or lock.exists():
        raise FileExistsError(dest)
    missing = {k: v for k, v in pairs.items() if k not in prior}
    print(name, len(pairs), "distinct,", len(missing), "new", flush=True)
    net, tok = detector(device)
    ids = (
        tok(list(missing.values()), truncation=False, verbose=False)["input_ids"]
        if missing
        else []
    )
    sizes = {k: len(v) for k, v in zip(missing, ids, strict=True)}
    ordered = sorted(missing, key=sizes.get)
    seen = {}

    def add(r):
        k = r["sha256"]
        if (
            k != ordered[len(seen)]
            or r["tokens"] != sizes[k]
            or not 0 <= r["score"] <= 1
            or abs(1 - r["score"] - r["consistent"]) > 2e-6
        ):
            raise ValueError(k)
        seen[k] = r

    config = dict(
        checkpoint=REV,
        device=device,
        batch=batch,
        source=digest(__file__),
        inputs=text_hash(json.dumps(list(pairs))),
        original=digest(RAW),
    )
    run = OUT / (name + ".run.json")
    if run.exists():
        if config != load(run):
            raise ValueError("Changed inference")
    else:
        save(run, config)
    if tmp.exists():
        for r in lines(tmp):
            add(r)
    start = time.monotonic()
    with tmp.open("a") as f:
        for i in range(len(seen), len(ordered), batch):
            keys = ordered[i : i + batch]
            lens, probs = predict(net, tok, [missing[k] for k in keys], device)
            for k, n, (p, c) in zip(keys, lens, probs, strict=True):
                rec = dict(sha256=k, tokens=n, score=p, consistent=c)
                add(rec)
                print(json.dumps(rec, allow_nan=False), file=f)
            f.flush()
            if i % 160 == 0 or len(seen) == len(ordered):
                print(
                    "Scored",
                    len(seen),
                    max(lens),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    if set(seen) != set(missing):
        raise ValueError("Missing scores")
    tmp.rename(dest)
    save(lock, {str(p): digest(p) for p in [dest, run]})
    return {**prior, **seen}


def get_cache(name):
    check(load(OUT / (name + ".lock.json")))
    return {r["sha256"]: r for r in lines(OUT / (name + ".jsonl"))}


def main(device):
    protect()
    units = []
    pairs = {}
    for key, ctx, text in examples():
        parts = []
        for a, b in sentences(text):
            p = prompt(ctx, text[a:b])
            h = text_hash(p)
            pairs[h] = p
            parts.append(dict(start=a, end=b, sha256=h))
        if not parts:
            raise ValueError(key)
        units.append(dict(key=key, units=parts))
    if Counter(r["key"][0] for r in units) != SIZES:
        raise ValueError("Missing inputs")
    print("Sentence groups", sum(len(r["units"]) for r in units), flush=True)
    scores = score_unique(pairs, cache(), "sentences", device)
    for row in units:
        for u in row["units"]:
            u["hhem"] = scores[u["sha256"]]["score"]
    save(OUT / "units.json", units)
    save(OUT / "units.lock.json", {str(OUT / "units.json"): digest(OUT / "units.json")})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mps")
