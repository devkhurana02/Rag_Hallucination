"""Sample one fresh how/why question per new SQuAD article."""

import re
from datetime import datetime, timezone
from verbosity_sources import nearest, norm, h, read
from confirm400 import (
    LOCK,
    ARCHIVE,
    SOURCE,
    MANIFEST,
    Path,
    load,
    write,
    verify,
    checksum,
)


def select():
    prior = [
        r
        for s in ("verbosity", "calibration400")
        for r in load(Path("data") / s / "sources.json")
    ]
    old = {
        r["source_id"]: r
        for name in ("train", "test")
        for r in read(Path(f"data/{name}.jsonl"))
    }
    assert len(prior) == 132 and len(old) == 989
    articles = {norm(r["article"].replace("_", " ")) for r in prior}
    items = []
    for a in load(ARCHIVE)["data"]:
        if norm(a["title"].replace("_", " ")) in articles:
            continue
        for p in a["paragraphs"]:
            text = p["context"]
            if not 110 <= len(text.split()) <= 205:
                continue
            for qa in p["qas"]:
                q = qa["question"].strip()
                if (
                    q.endswith("?")
                    and 5 <= len(q.split()) <= 25
                    and re.match(
                        r"^(why |how (did|do|does|is|are|was|were|can|has|have) )",
                        q,
                        re.I,
                    )
                ):
                    items.append(
                        dict(
                            id=qa["id"],
                            question=q,
                            context=text,
                            article=a["title"],
                            evidence_hash=h(text),
                        )
                    )
    for field, cut in [("question", 0.75), ("context", 0.65)]:
        history = [
            s
            for r in old.values()
            for s in re.split("passage [123]:", r[field])
            if s.strip()
        ] + [r[field] for r in prior]
        for item, v in zip(items, nearest(items, field, history), strict=True):
            item["max_" + field + "_similarity"] = round(float(v), 10)
        used = set(map(norm, history))
        items = [
            r
            for r in items
            if r["max_" + field + "_similarity"] < cut and norm(r[field]) not in used
        ]
    seen = {k: set() for k in ["id", "question", "article", "context"]}
    result = []
    for r in sorted(items, key=lambda r: h("confirm400-v1/" + r["id"])):
        if any(norm(r[k]) in v for k, v in seen.items()):
            continue
        for k, v in seen.items():
            v.add(norm(r[k]))
        result.append(r)
        if len(result) == 100:
            break
    assert len(result) == 100 and not {x["id"] for x in result} & {
        x["id"] for x in prior
    }
    return result


if __name__ == "__main__":
    verify(load(LOCK / "protocol.json")["hashes"])
    rows = select()
    write(SOURCE, rows)
    write(
        MANIFEST,
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            archive="https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
            hashes={
                str(p): checksum(p)
                for p in [
                    ARCHIVE,
                    SOURCE,
                    LOCK / "protocol.json",
                    Path("confirm400.py"),
                ]
            },
        ),
    )
    print(len(rows), len(set(r["article"] for r in rows)))
