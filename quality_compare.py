"""Replay every candidate from cached detector outputs. No labels enter the release logic."""

from collections import Counter
import json, csv, statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from quality_common import (
    OUT,
    ROOT,
    REPO,
    N,
    guard,
    verify_stage,
    check,
    digest,
    save,
    load,
    lines,
    text_hash,
    lock,
)
from quality_infer import records, collect, generate_decisions, apply_gates, require
from quality_policy import verified
from revision_policy import render, fingerprint
from revision_snapshot import verify

RESULT = OUT / "comparison"
MATCHED = ("quality", "first", "ranked")
NATURAL = tuple(m + "_natural" for m in MATCHED)


def replay(name):
    import numpy as np

    guard()
    verify_stage(name + "_inference")
    rows = list(records(name))
    d = OUT / name
    prompts, originals, spans, texts = collect(rows)
    scores = {r["sha256"]: r for r in lines(d / "hhem.jsonl")}
    require(prompts.keys() == scores.keys(), "Missing full evidence scores")
    meta = load(d / "minilm.json")
    require(
        meta["input"] == text_hash(json.dumps(texts))
        and meta["hash"] == digest(d / "vectors.npy"),
        "Embedding replay failed",
    )
    vectors = dict(
        zip(texts, np.load(d / "vectors.npy", allow_pickle=False), strict=True)
    )

    def cosine(x, y):
        return float(vectors[x] @ vectors[y])

    def lettuce(stage, expected):
        scores = {r["sha256"]: r for r in lines(d / stage / "lettuce.jsonl")}
        require(scores.keys() == expected.keys(), "Incomplete LettuceDetect run")
        return scores

    trace, todo = generate_decisions(
        rows, spans, scores, lettuce("originals", originals), cosine
    )
    apply_gates(trace, lettuce("rechecks", todo))
    require(trace == load(d / "actions.json"), "Decision replay mismatch")
    for r, s in zip(trace, rows, strict=True):
        for m in ("first", "quality"):
            p = r[m]
            if p is not None:
                require(
                    not r["base"]
                    and not r["refusal"]
                    and verified(p["lettuce"], p["hhem"]),
                    "Invalid release",
                )
                require(
                    render(s["response"], p["ranges"]) == p["response"]
                    and fingerprint(dict(s, response=p["response"])) == p["id"],
                    "Edit mismatch",
                )
                require(
                    m != "quality" or p["quality_check"] == "eligible", "Rejected edit"
                )
        require(not r["refusal"] or not any(r["policies"].values()), "Refusal released")
        require(
            not r["base"] or set(r["policies"].values()) == {"original"},
            "Original modified",
        )
    counts = [sum(bool(r["policies"][m]) for r in trace) for m in MATCHED]
    require(len(set(counts)) == 1, "Different primary coverage")
    require(
        sum(bool(r["policies"]["quality_natural"]) for r in trace)
        == sum(bool(r["policies"]["ranked_natural"]) for r in trace),
        "Different overall coverage",
    )
    return rows, trace


def assemble():
    ledger = []
    items = {}
    for name in ("qwen", "mistral"):
        rows, trace = replay(name)
        for s, r in zip(rows, trace, strict=True):
            refs = {}
            for m in ("original", "quality", "first"):
                if m != "original" and not r[m]:
                    continue
                t = s["response"] if m == "original" else r[m]["response"]
                item = dict(question=s["question"], context=s["context"], response=t)
                h = fingerprint(item)
                require(h not in items or items[h] == item, "Conflicting content")
                items[h] = item
                refs[m] = h
            ledger.append(
                dict(
                    id=s["id"],
                    article=s["article"],
                    model=name,
                    words=r["words"],
                    base=r["base"],
                    refusal=r["refusal"],
                    at_limit=r["at_limit"],
                    risk=r["risk"],
                    outputs=refs,
                    decisions={
                        m: refs.get(v) if v is None else refs[v]
                        for m, v in r["policies"].items()
                    },
                    quality_extension=bool(
                        r["quality"] and len(r["quality"]["indices"]) > 1
                    ),
                    checks=dict(Counter(p["quality_check"] for p in r["candidates"])),
                    generated_candidates=len(r["candidates"]),
                    detector_checked=sum("lettuce" in p for p in r["candidates"]),
                )
            )
    require(
        len(ledger) == N * 2
        and len({(r["id"], r["model"]) for r in ledger}) == N * 2
        and len(set(r["article"] for r in ledger)) == N,
        "Bad paired design",
    )
    require(
        {v for r in ledger for v in r["outputs"].values()} == set(items),
        "Lost review case",
    )
    return ledger, items


def csvfile(dest, rows):
    with dest.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def describe(ledger, items):
    policies = []
    diagnostics = {}
    overlap = []
    for name in ("all", "qwen", "mistral"):
        rr = [r for r in ledger if name == "all" or r["model"] == name]
        shared = [r for r in rr if {"first", "quality"} <= set(r["outputs"])]
        counts = Counter()
        for r in rr:
            counts.update(r["checks"])
        diagnostics[name] = dict(
            n=len(rr),
            refusals=sum(r["refusal"] for r in rr),
            capped=sum(r["at_limit"] for r in rr),
            original_median_words=statistics.median(r["words"] for r in rr),
            length_target=sum(70 <= r["words"] <= 100 for r in rr),
            candidates=sum(r["generated_candidates"] for r in rr),
            checked=sum(r["detector_checked"] for r in rr),
            quality_checks=counts,
            shared_edits=len(shared),
            identical=sum(
                r["outputs"]["quality"] == r["outputs"]["first"] for r in shared
            ),
            only_quality=sum(
                "quality" in r["outputs"] and "first" not in r["outputs"] for r in rr
            ),
            only_first=sum(
                "first" in r["outputs"] and "quality" not in r["outputs"] for r in rr
            ),
        )
        for key in rr[0]["decisions"]:
            taken = [r for r in rr if r["decisions"][key]]
            adds = [r for r in taken if not r["base"]]
            edits = [r for r in adds if r["outputs"]["original"] != r["decisions"][key]]

            def words(r):
                return len(items[r["decisions"][key]]["response"].split())

            policies.append(
                dict(
                    group=name,
                    policy=key,
                    n=len(rr),
                    released=len(taken),
                    withheld=len(rr) - len(taken),
                    coverage=len(taken) / len(rr),
                    added=len(adds),
                    edits=len(edits),
                    extensions=sum(
                        key.startswith("quality") and r["quality_extension"]
                        for r in edits
                    ),
                    median_words=(
                        statistics.median(map(words, taken)) if taken else None
                    ),
                    median_added_words=(
                        statistics.median(map(words, adds)) if adds else None
                    ),
                    words_removed=sum(r["words"] - words(r) for r in edits),
                    in_requested_length=sum(70 <= words(r) <= 100 for r in taken),
                )
            )
        for q, alt in [
            ("quality", "first"),
            ("quality", "ranked"),
            ("first", "ranked"),
            ("quality_natural", "first_natural"),
        ]:
            same = [r for r in rr if r["decisions"][q] and r["decisions"][alt]]
            overlap.append(
                dict(
                    group=name,
                    policy=q,
                    comparison=alt,
                    both=len(same),
                    different_text=sum(
                        r["decisions"][q] != r["decisions"][alt] for r in same
                    ),
                    only_left=sum(
                        bool(r["decisions"][q]) and not r["decisions"][alt] for r in rr
                    ),
                    only_right=sum(
                        bool(r["decisions"][alt]) and not r["decisions"][q] for r in rr
                    ),
                )
            )
    return policies, diagnostics, overlap


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    ledger, items = assemble()
    policies, diagnostics, overlap = describe(ledger, items)
    diagnostics["unique_reviews"] = len(items)
    diagnostics["output_versions"] = sum(len(r["outputs"]) for r in ledger)
    diagnostics["inputs"] = dict()
    for name in ("qwen", "mistral"):
        d = OUT / name
        diagnostics["inputs"][name] = dict(
            hhem=sum(1 for _ in lines(d / "hhem.jsonl")),
            lettuce_drafts=sum(1 for _ in lines(d / "originals/lettuce.jsonl")),
            lettuce_edits=sum(1 for _ in lines(d / "rechecks/lettuce.jsonl")),
            sentence_groups=sum(len(r["units"]) for r in load(d / "actions.json")),
        )
    with TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        csvfile(folder / "coverage.csv", policies)
        csvfile(folder / "overlap.csv", overlap)
        save(folder / "summary.json", diagnostics)
        save(folder / "ledger.json", ledger)
        save(folder / "items.json", items)
        guard()
        verify()
        folder.rename(RESULT)
    lock(
        "comparison",
        [
            Path(__file__),
            OUT / "mistral_inference.lock.json",
            OUT / "qwen_inference.lock.json",
            *sorted(RESULT.iterdir()),
        ],
    )
    print(len(ledger), "inputs", len(items), "unique texts per reviewer")
    for r in policies:
        if r["group"] == "all":
            print(r["policy"], r["released"], r["added"], r["extensions"])


if __name__ == "__main__":
    main()
