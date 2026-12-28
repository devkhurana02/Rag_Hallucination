"""Reverify actionable edits. Lock predictions before adjudicated labels are joined."""

import json, sys, time
from datetime import datetime, timezone
from benchmark import infer, MODEL, REV
from hhem_predict import digest, save, load, lines, check, text_hash
from revision_snapshot import OUT, REPO, verify
from revision_claims import score_unique, cache, get_cache, prompt
from revision_policy import build, disposition, gate

DECISIONS = OUT / "decisions.jsonl"
FREEZE = OUT / "inference.json"


def lettuce(todo, device):
    from huggingface_hub import snapshot_download
    from lettucedetect.models.inference import HallucinationDetector

    path = snapshot_download(MODEL, revision=REV, local_files_only=True)
    model = HallucinationDetector(method="transformer", model_path=path, device=device)
    out = OUT / "lettuce.jsonl"
    temp = OUT / "lettuce.partial"
    run = OUT / "lettuce.run.json"
    cfg = dict(
        checkpoint=MODEL,
        revision=REV,
        source=digest(__file__),
        device=device,
        inputs=text_hash(json.dumps(list(todo))),
    )
    if run.exists():
        if cfg != load(run):
            raise ValueError("Changed inputs")
    else:
        save(run, cfg)
    seen = {}

    def add(d):
        h = d["sha256"]
        if (
            h not in todo
            or h in seen
            or not 0 <= d["score"] <= 1
            or bool(d["spans"]) != (d["score"] > 0.5)
        ):
            raise ValueError("Invalid recheck")
        seen[h] = d

    if out.exists():
        check(load(OUT / "lettuce.lock.json"))
        for d in lines(out):
            add(d)
    else:
        if temp.exists():
            for d in lines(temp):
                add(d)
        started = time.monotonic()
        with temp.open("a") as f:
            for h, r in todo.items():
                if h in seen:
                    continue
                result, _, _ = infer(model, r)
                d = dict(
                    sha256=h,
                    **{k: result[k] for k in ("score", "spans", "input_length")}
                )
                add(d)
                print(json.dumps(d, allow_nan=False), file=f, flush=True)
                if len(seen) % 40 == 1 or len(seen) == len(todo):
                    print(
                        len(seen),
                        len(todo),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
        temp.rename(out)
        save(OUT / "lettuce.lock.json", {str(p): digest(p) for p in [run, out]})
    if seen.keys() != todo.keys():
        raise ValueError("Missing candidates")
    return seen


def main(device):
    verify()
    if DECISIONS.exists() or FREEZE.exists():
        raise FileExistsError("Decisions already locked")
    drafts, todo = build()
    print(len(todo), "candidate inputs", flush=True)
    pairs = {}
    ref = {}
    for k, r in todo.items():
        x = prompt(r["context"], r["response"])
        ref[k] = text_hash(x)
        pairs[ref[k]] = x
    for row in drafts.values():
        p = row["proposals"]["clause"]
        if "core" in p:
            x = prompt(todo[p["sha256"]]["context"], p["core"])
            p["core_sha256"] = text_hash(x)
            pairs[p["core_sha256"]] = x
    hh = {**cache(), **get_cache("sentences")}
    if (OUT / "candidates.lock.json").exists():
        hh.update(get_cache("candidates"))
    else:
        hh = score_unique(pairs, hh, "candidates", device)
    ld = lettuce(todo, device)
    with DECISIONS.open("x") as f:
        for key, row in drafts.items():
            base = row["original"]
            for method, p in row["proposals"].items():
                if p["reason"] == "proposed":
                    h = p["sha256"]
                    score = ld[h]["score"]
                    n = len(p["response"].split())
                    if "core" in p:
                        p["core_hhem"] = hh[p["core_sha256"]]["score"]
                    p.update(
                        lettuce=score,
                        words=n,
                        hhem=hh[ref[h]]["score"],
                        hhem_sha256=ref[h],
                        updated=gate(key, score, n),
                        fixed_length=gate(key, score, base["words"]),
                    )
                p["actions"] = {b: disposition(base, p, b) for b in base["decisions"]}
                if method == "selective":
                    p["fixed_actions"] = {
                        b: disposition(base, p, b, True) for b in base["decisions"]
                    }
            print(json.dumps(row, allow_nan=False), file=f)
    inputs = [p for p in OUT.iterdir() if p.is_file() and p.name != ".DS_Store"]
    inputs.extend(
        REPO / name
        for name in [
            "revision_policy.py",
            "revision_claims.py",
            "revision_snapshot.py",
            "revision_recheck.py",
        ]
    )
    verify()
    save(
        FREEZE,
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            answers=len(drafts),
            rechecked=len(todo),
            hashes={str(p): digest(p) for p in sorted(inputs)},
        ),
    )
    print("Locked", FREEZE, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mps")
