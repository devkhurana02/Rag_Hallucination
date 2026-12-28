"""Produce two method-blind independent packets for the complete output union."""

from pathlib import Path
from collections import defaultdict, Counter
import json, random
from tempfile import TemporaryDirectory
from quality_common import OUT, REPO, load, save, verify_stage, guard, lock, text_hash
from quality_compare import RESULT, require
from revision_review import FIELDS
from revision_policy import fingerprint

REVIEW = OUT / "review"


def order(items, slot):
    """Spread repeated questions and counterbalance within-question order across slots."""
    groups = defaultdict(list)
    for h, v in items.items():
        require(
            fingerprint(v) == h and set(v) == {"context", "response", "question"},
            "Invalid item",
        )
        groups[v["question"]].append(h)
    seq = []
    for q, group in sorted(groups.items()):
        ids = sorted(group, key=lambda h: text_hash("quality-permutation/" + h))
        if slot == "B":
            ids.reverse()
        phase = random.Random(text_hash("quality-phase/" + slot + q)).uniform(
            0.05, 0.95
        )
        for j, h in enumerate(ids):
            seq.append(((j + phase) / len(ids), h))
    return [h for _, h in sorted(seq)]


def packet(items, slot):
    ids = order(items, slot)
    run = "quality-" + slot + "-" + text_hash(json.dumps(ids))[:18]
    aliases = {text_hash(f"{run}/{i}")[:16]: h for i, h in enumerate(ids)}
    require(
        len(aliases) == len(items) and set(aliases.values()) == set(items),
        "Bad packet permutation",
    )
    public = dict(
        run=run,
        slot=slot,
        fields=FIELDS,
        items=[dict(id=k, **items[h]) for k, h in aliases.items()],
    )
    return public, dict(run=run, aliases=aliases)


def audit(items, key):
    positions = {}
    for slot in "AB":
        public, ref = packet(items, slot)
        require(key[slot] == ref, "Alias mismatch")
        html = (REVIEW / f"Reviewer_{slot}.html").read_text()
        stored = json.loads(html.split('id="dataset">')[1].split("</script>")[0])
        require(stored == public, "HTML content mismatch")
        pos = defaultdict(list)
        for i, h in enumerate(ref["aliases"].values()):
            pos[items[h]["question"]].append((i, h))
        positions[slot] = pos
    require(
        set(key["A"]["aliases"]).isdisjoint(key["B"]["aliases"]), "Overlapping aliases"
    )
    for q in positions["A"]:
        require(
            [h for _, h in positions["A"][q]]
            == [h for _, h in reversed(positions["B"][q])],
            "Order imbalance",
        )
    return {
        s: min(
            (b[0] - a[0] for v in pos.values() for a, b in zip(v, v[1:])), default=None
        )
        for s, pos in positions.items()
    }


def main():
    guard()
    verify_stage("comparison")
    items = load(RESULT / "items.json")
    ledger = load(RESULT / "ledger.json")
    require(
        set(items) == {v for r in ledger for v in r["outputs"].values()},
        "Review union mismatch",
    )
    if REVIEW.exists():
        raise FileExistsError("Review packets already exist")
    template = REPO / "quality_review.html"
    private = {}
    with TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        for s in "AB":
            public, private[s] = packet(items, s)
            text = json.dumps(public, ensure_ascii=True).replace("<", "\\u003c")
            (folder / f"Reviewer_{s}.html").write_text(
                template.read_text().replace("__REVIEW_DATA__", text)
            )
        save(folder / "private_key.json", private)
        folder.rename(REVIEW)
    gaps = audit(items, private)
    save(
        REVIEW / "audit.json",
        dict(
            records=len(items),
            questions=len(set(t["question"] for t in items.values())),
            min_position_gap=gaps,
            count_by_question=dict(
                Counter(Counter(t["question"] for t in items.values()).values())
            ),
        ),
    )
    lock(
        "review",
        [
            Path(__file__),
            template,
            OUT / "comparison.lock.json",
            *sorted(REVIEW.iterdir()),
        ],
    )
    guard()
    print(len(items), "answers in each packet", gaps)


if __name__ == "__main__":
    main()
