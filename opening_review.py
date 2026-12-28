"""Build offline, method-blind packets after locking verification outcomes."""
from collections import defaultdict, Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from opening_study import OUT, REPO, activate
from opening_pipeline import BASE, RESULT, replay
from hhem_predict import text_hash, save, load
from revision_review import FIELDS

REVIEW = OUT / "review"
TEMPLATE = REPO / "quality_review.html"


def packet(items, slot):
    from quality_review import order
    ordered = order(items, slot)
    run = f"opening-{slot}-" + text_hash(json.dumps(ordered))[:20]
    aliases = {text_hash(f"{run}/{i}")[:16]: h for i,h in enumerate(ordered)}
    if len(aliases) != len(items) or set(aliases.values()) != set(items):
        raise ValueError("Incomplete or colliding reviewer IDs")
    return (dict(run=run, slot=slot, fields=FIELDS,
                 items=[dict(id=i, **items[h]) for i,h in aliases.items()]),
            dict(run=run, aliases=aliases))


def html(public):
    data = json.dumps(public, ensure_ascii=True).replace("<","\\u003c")
    template = TEMPLATE.read_text().replace('"quality-"', '"opening-"')
    template = template.replace("Grounded answer review ·", "Evidence review ·")
    template = template.replace("Review instructions", "How to judge each answer")
    template = template.replace(
        "Record a short note for concerns.",
        "Record a short note for concerns. Save a draft before taking a break. "
        "Use Export final JSON after rating every answer."
    )
    return template.replace("__REVIEW_DATA__", data)


def audit(items, directory=REVIEW):
    private = load(directory/"private_key.json")
    positions = {}
    for s in "AB":
        data, ref = packet(items,s)
        source = (directory/f"Reviewer_{s}.html").read_text()
        actual = json.loads(source.split('id="dataset">')[1].split("</script>")[0])
        if ref != private[s] or data != actual or source != html(data):
            raise ValueError("Invalid packet")
        pos = defaultdict(list)
        for i,r in enumerate(data["items"]):
            if set(r) != {"id","question","context","response"}:
                raise ValueError("Metadata leaked")
            pos[r["question"]].append((i,ref["aliases"][r["id"]]))
        positions[s] = pos
    if set(private["A"]["aliases"]) & set(private["B"]["aliases"]):
        raise ValueError("Review IDs overlap")
    for q in positions["A"]:
        if [h for i,h in positions["A"][q]] != [h for i,h in reversed(positions["B"][q])]:
            raise ValueError("Unbalanced order")
    gaps = {s:min((j-i for group in pos.values() for (i,_),(j,_) in zip(group,group[1:])),
                 default=None) for s,pos in positions.items()}
    return dict(records=len(items), questions=len(positions["A"]), minimum_spacing=gaps,
                versions_per_question=dict(Counter(len(v) for v in positions["A"].values())))


def main():
    from quality_common import guard, lock, verify_stage
    from quality_compare import assemble
    from opening_sources import sample
    from opening_study import ROOT
    guard()
    verify_stage("results")
    if REVIEW.exists():
        raise FileExistsError(REVIEW)
    if sample()[0] != load(ROOT/"sources.json"):
        raise ValueError("Fresh-source replay differs")
    prior, items = assemble()
    if prior != load(BASE/"ledger.json") or items != load(BASE/"items.json"):
        raise ValueError("Baseline replay failed")
    rows, items, checks = replay()
    if (rows != load(RESULT/"ledger.json") or checks != load(RESULT/"checks.json")
            or items != load(RESULT/"items.json")):
        raise ValueError("Claim verification replay failed")
    union = {h for r in rows for h in [r["opening_id"], *r["outputs"].values()]}
    if not {h for r in rows for h in r["decisions"].values() if h} <= union:
        raise ValueError("Missing policy output")
    if union != set(items):
        raise ValueError("Incomplete review union")
    with TemporaryDirectory(dir=OUT) as tmp:
        d = Path(tmp)
        key = {}
        for s in "AB":
            data, key[s] = packet(items,s)
            (d/f"Reviewer_{s}.html").write_text(html(data))
        save(d/"private_key.json",key)
        stats = audit(items,d)
        stats.update(versions=sum(len(r["outputs"])+1 for r in rows),
                     exact_duplicates=sum(len(r["outputs"])+1 for r in rows)-len(items))
        save(d/"audit.json",stats)
        d.rename(REVIEW)
    lock("review",[OUT/"results.lock.json",TEMPLATE,Path(__file__),*sorted(REVIEW.iterdir())])
    guard()
    print(stats)


if __name__ == "__main__":
    activate()
    main()
