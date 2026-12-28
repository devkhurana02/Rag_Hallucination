"""Local, model-blind quality review. Never reuse original labels for these ratings."""

from collections import Counter, defaultdict
import json, random, sys
from pathlib import Path
from hhem_predict import check, load, save, text_hash, digest, lines
from revision_policy import fingerprint, originals
from revision_recheck import FREEZE, DECISIONS
from revision_snapshot import OUT, REPO

REVIEW = OUT / "review"
FIELDS = {
    "grounding": ["Supported", "Unsupported", "Unsure"],
    "answer": ["Complete", "Partial", "None", "Unsure"],
    "coherence": ["Coherent", "Broken", "Unsure"],
    "detail": ["Useful explanation", "Bare answer", "Distracting", "Unsure"],
}


def tasks():
    check(load(FREEZE)["hashes"])
    data = originals()
    items = {}
    links = defaultdict(list)
    for r in lines(DECISIONS):
        key = tuple(r["key"])
        if (
            key[0] != "confirm400"
            or r["proposals"]["selective"]["actions"]["15"] != "revised"
        ):
            continue
        src = data[key]
        for variant in ["selective", "original", "first"]:
            if variant == "original":
                answer = src["response"]
            else:
                p = r["proposals"][variant]
                if p["actions"]["15"] != "revised":
                    continue
                answer = p["response"]
            item = dict(
                question=src["question"], context=src["context"], response=answer
            )
            h = fingerprint(item)
            items[h] = item
            links[h].append(dict(key=key, variant=variant))
    if not items:
        raise ValueError("No edits")
    return items, dict(links)


def packet(items, slot):
    seed = 8621 if slot == "A" else 4309
    rng = random.Random(seed)
    by_question = defaultdict(list)
    for h, r in items.items():
        by_question[r["question"]].append(h)
    for ids in by_question.values():
        rng.shuffle(ids)
    order = []
    while any(by_question.values()):
        keys = [q for q, v in by_question.items() if v]
        rng.shuffle(keys)
        if order and len(keys) > 1 and items[order[-1]]["question"] == keys[0]:
            keys[0], keys[1] = keys[1], keys[0]
        order.extend(by_question[q].pop() for q in keys)
    run = "revision-" + slot + "-" + text_hash(json.dumps(order))[:16]
    aliases = {text_hash(f"{run}-{i}")[:14]: h for i, h in enumerate(order)}
    if set(aliases.values()) != set(items):
        raise ValueError("Packet mismatch")
    public = dict(
        run=run,
        slot=slot,
        fields=FIELDS,
        items=[dict(id=k, **items[h]) for k, h in aliases.items()],
    )
    return public, dict(run=run, aliases=aliases)


def generate():
    items, links = tasks()
    template = (REPO / "revision_review.html").read_text()
    REVIEW.mkdir()
    private = dict(links=links)
    for slot in "AB":
        public, private[slot] = packet(items, slot)
        payload = json.dumps(public, ensure_ascii=True).replace("<", "\\u003c")
        with (REVIEW / f"revision-{slot}.html").open("x") as f:
            f.write(template.replace("__REVIEW_DATA__", payload))
    save(REVIEW / "private_key.json", private)
    save(
        REVIEW / "checksums.json", {str(p): digest(p) for p in sorted(REVIEW.iterdir())}
    )
    print(
        len(items),
        "items per reviewer",
        Counter(w["variant"] for a in links.values() for w in a),
    )


def decode(payload, ref):
    if payload["run"] != ref["run"] or Counter(
        r["id"] for r in payload["records"]
    ) != Counter(ref["aliases"].keys()):
        raise ValueError("Different packet, incomplete export or duplicate")
    labels = {}
    for r in payload["records"]:
        if any(r.get(k) not in choices for k, choices in FIELDS.items()):
            raise ValueError("Incomplete rating")
        labels[ref["aliases"][r["id"]]] = {k: r[k] for k in FIELDS}
    return labels


def compare(paths):
    check(load(REVIEW / "checksums.json"))
    private = load(REVIEW / "private_key.json")
    a, b = [decode(load(p), private[slot]) for slot, p in zip("AB", paths, strict=True)]
    items, links = tasks()
    if a.keys() != b.keys() or a.keys() != links.keys():
        raise ValueError("Review alignment mismatch")
    disputes = []
    for h in a:
        if a[h] != b[h] or "Unsure" in a[h].values():
            disputes.append(
                dict(
                    id=h,
                    **items[h],
                    review_a=a[h],
                    review_b=b[h],
                    resolution={k: "" for k in FIELDS},
                )
            )
    from sklearn.metrics import cohen_kappa_score

    agreement = {}
    for k in FIELDS:
        x, y = ([r[h][k] for h in a] for r in (a, b))
        agreement[k] = dict(
            matches=sum(i == j for i, j in zip(x, y)),
            n=len(a),
            kappa=float(cohen_kappa_score(x, y)) if len(set(x + y)) > 1 else None,
        )
    run = text_hash(json.dumps([digest(p) for p in paths]))
    save(
        REVIEW / ("disputes-" + run[:12] + ".json"),
        dict(run=run, agreement=agreement, records=disputes),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate()
    else:
        compare([Path(p) for p in sys.argv[1:]])
