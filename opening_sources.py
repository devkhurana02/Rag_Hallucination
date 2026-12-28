"""Select fresh questions and freeze the study without looking at SQuAD reference answers."""

from datetime import datetime, timezone
from pathlib import Path
import json, re
from hhem_predict import load, check, save, digest, lines, text_hash as h
from revision_snapshot import verify
from verbosity_sources import norm, nearest
from sklearn.feature_extraction.text import TfidfVectorizer
from quality_common import ROOT, OUT, REPO, guard, N, STUDY


def stratum(q):
    if re.match(r"^(why |how (did|do|does|is|are|was|were|can|has|have) )", q, re.I):
        return 0
    if re.match(r"^how (?!many|much|old|long|often|far|large)", q, re.I):
        return 1
    if re.match(r"^what (?:caus|effect|reason|influenc|impact|led|role|result|purpose|happen|factor|process|made|allow|chang|contribut|explain|motiv|prompt|prevent|help|(?:is|was|are|were) (?:the |a |an )?(?:difference|purpose|reason|role|cause|effect|impact|process|relationship|main|function|significance|result|advantage|consequence|method|problem|benefit))",q,re.I):
        return 2
    if re.match(r"^what (?:type|kind|form|did |does |do |would |can |will |were |has |are )",q,re.I):
        return 3
    return 4


def sample():
    previous = [
        r
        for folder in ("verbosity", "calibration400", "confirm400", "quality", "claim_verify")
        for r in load(Path("data") / folder / "sources.json")
    ]
    history = {
        r["source_id"]: r
        for split in ("train", "test")
        for r in lines(f"data/{split}.jsonl")
    }
    if (len(previous), len(history)) != (432, 989):
        raise ValueError("Historical cohort changed")
    articles = {norm(r["article"].replace("_", " ")) for r in previous}
    used_ids = {r["id"] for r in previous}
    items = []
    for a in load("data/confirm400/train-v1.1.json")["data"]:
        if norm(a["title"].replace("_", " ")) in articles:
            continue
        for p in a["paragraphs"]:
            ctx = p["context"]
            if not 90 <= len(ctx.split()) <= 205:
                continue
            for qa in p["qas"]:
                q = qa["question"].strip()
                if (
                    qa["id"] not in used_ids
                    and q.endswith("?")
                    and 5 <= len(q.split()) <= 25
                    and stratum(q) < 4
                ):
                    items.append(
                        dict(
                            id=qa["id"],
                            question=q,
                            stratum=stratum(q),
                            context=ctx,
                            article=a["title"],
                            evidence_hash=h(ctx),
                        )
                    )
    limits = {"question": 0.75, "context": 0.65}
    for field, limit in limits.items():
        old = [
            s
            for r in history.values()
            for s in re.split("passage [123]:", r[field])
            if s.strip()
        ] + [r[field] for r in previous]
        seen = set(map(norm, old))
        for r, v in zip(items, nearest(items, field, old), strict=True):
            r["max_" + field + "_similarity"] = round(float(v), 10)
        items = [
            r
            for r in items
            if norm(r[field]) not in seen and r["max_" + field + "_similarity"] < limit
        ]
    items.sort(key=lambda r: (r["stratum"], len(r["context"].split()) < 110, h("opening-v1/" + r["id"])))
    vectors = {
        k: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
            [norm(r[k]) for r in items]
        )
        for k in limits
    }
    indices = []
    for i, r in enumerate(items):
        article = norm(r["article"].replace("_", " "))
        if article in articles:
            continue
        if indices and any(
            (x[i] @ x[indices].T).max() >= limits[k] for k, x in vectors.items()
        ):
            continue
        indices.append(i)
        articles.add(article)
        if len(indices) == N:
            break
    if len(indices) != N:
        raise ValueError(f"Only {len(indices)} fresh sources")
    result = [items[i] for i in indices]
    return result, dict(
        old_controlled=len(previous),
        strata=[sum(r["stratum"]==i for r in result) for i in range(4)],
        old_ragtruth=len(history),
        available=len(items),
        used=len(result),
        shorter_contexts=sum(len(r["context"].split())<110 for r in result),
        prior_max={
            k: max(r["max_" + k + "_similarity"] for r in result) for k in limits
        },
        internal_max={
            k: float(
                max((x[i] @ x[indices[:j]].T).max() for j, i in enumerate(indices) if j)
            )
            for k, x in vectors.items()
        },
    )


def main():
    verify()
    check(load("data/confirm400/manifest.json")["hashes"])
    check(load("reports/claim_revision/human_final/manifest.json"))
    check(load("reports/quality/completed_checksums.json"))
    check(load("reports/quality/human-ea9ab185bf64/final/checksums.json"))
    check(load("reports/claim_verify/completed_checksums.json"))
    check(load("reports/claim_verify/human-fd0c230e55ef/final/checksums.json"))
    records, summary = sample()
    if ROOT.exists() or OUT.exists():
        raise FileExistsError("Use a fresh archive")
    previous = {
        str(p): digest(p)
        for p in Path("reports").rglob("*")
        if p.is_file() and not p.name.startswith(".")
    }
    ROOT.mkdir()
    OUT.mkdir()
    save(OUT / "prior.json", previous)
    save(ROOT / "sources.json", records)
    plan = OUT / "protocol.md"
    plan.write_bytes((REPO / "experiments/opening/protocol.md").read_bytes())
    locked = [
        ROOT / "sources.json",
        OUT / "prior.json",
        plan,
        Path("data/confirm400/train-v1.1.json"),
        Path("data/quality/sources.json"),
        Path("data/claim_verify/sources.json"),
        REPO / "configs/live.json",
        Path("data/confirm400/frozen/models.json"),
        REPO / "configs/confirmatory.json",
    ]
    locked.extend(
        REPO / (m + ".py")
        for m in [
            "verbosity_generate",
            "generate_shift",
            "confirm_stream",
            "stream_mistral",
            "opening_sources", "opening_study", "opening_policy", "opening_pipeline",
            "verify_claims", "verify_policy", "verify_no_example", "verify_pipeline", "quality_infer", "quality_compare", "revision_recheck",
            "quality_common",
            "quality_generate",
            "quality_policy",
            "revision_policy",
            "revision_claims",
            "benchmark",
            "hhem_predict",
            "retrieval",
        ]
    )
    locked.extend(
        p
        for p in Path("data/verbosity/mistral_files").iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    save(
        STUDY,
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            sampling=summary,
            hashes={str(p): digest(p) for p in locked},
        ),
    )
    guard()
    print(summary, len(previous), "prior report files protected")


if __name__ == "__main__":
    raise SystemExit("Use opening_study.py setup")
