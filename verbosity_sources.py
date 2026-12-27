"""Deterministic, label-free sampling of new question and evidence pairs."""

import json, re
from pathlib import Path
from hashlib import sha256
from prepare import read
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path("data/verbosity")


def h(s):
    return sha256(s.encode()).hexdigest()


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def nearest(items, field, prior):
    old = list(set(map(norm, prior)))
    new = [norm(r[field]) for r in items]
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(old + new)
    return (x[len(old) :] @ x[: len(old)].T).max(axis=1).toarray().ravel()


def main():
    data = json.loads((ROOT / "dev-v1.1.json").read_text())["data"]
    old = {
        r["source_id"]: r
        for part in ["train", "test"]
        for r in read(Path("data/" + part + ".jsonl"))
    }
    assert len(old) == 989
    items = []
    for article in data:
        for p in article["paragraphs"]:
            if not 110 <= len(p["context"].split()) <= 205:
                continue
            for qa in p["qas"]:
                question = qa["question"].strip()
                if (
                    question.endswith("?")
                    and re.match(
                        r"^(why |how (did|do|does|is|are|was|were|can|has|have) )",
                        question,
                        re.I,
                    )
                    and 7 <= len(question.split()) <= 22
                ):
                    items.append(
                        dict(
                            id=qa["id"],
                            article=article["title"],
                            question=question,
                            context=p["context"],
                            evidence_hash=h(p["context"]),
                        )
                    )
    for field, prior in [
        ("question", [r["question"] for r in old.values()]),
        (
            "context",
            [
                s
                for r in old.values()
                for s in re.split("passage [123]:", r["context"])
                if s.strip()
            ],
        ),
    ]:
        for r, x in zip(items, nearest(items, field, prior)):
            r["max_" + field + "_similarity"] = float(x)
    chosen = {}
    for r in sorted(items, key=lambda r: h("verbosity-v1/" + r["id"])):
        if r["max_question_similarity"] < 0.75 and r["max_context_similarity"] < 0.65:
            chosen.setdefault(r["article"], r)
    rows = list(chosen.values())[:32]
    assert (
        len({norm(r["question"]) for r in rows})
        == len({r["evidence_hash"] for r in rows})
        == 32
    )
    print(len(chosen), len(items))
    for r in rows:
        print(r["question"])
    path = ROOT / "sources.json"
    text = json.dumps(rows, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError("Changed source selection")
    path.write_text(text)


if __name__ == "__main__":
    main()
