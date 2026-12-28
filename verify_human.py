"""Validate independent exports, build an adjudicator, and score only after resolution."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from verify_study import activate, OUT, REPO
from verify_review import REVIEW, audit
from verify_no_example import BASE, RESULT
from hhem_predict import save, load, check, digest, text_hash
from revision_review import decode, FIELDS
from revision_adjudicate import summaries, pending, NAMES, validate
from revision_human import indicators, weights, interval


def paired(paths):
    from quality_common import guard, verify_stage
    guard()
    for stage in ("qwen","mistral","qwen_inference","mistral_inference","comparison",
                  "extraction","scoring","results","clean_extraction","clean_scoring","clean_results","review"):
        verify_stage(stage)
    items = load(BASE/"items.json")
    audit(items, REVIEW)
    key = load(REVIEW/"private_key.json")
    ratings, notes = [], []
    for s,p in zip("AB", paths, strict=True):
        packet = load(p)
        ratings.append(decode(packet,key[s]))
        notes.append({key[s]["aliases"][r["id"]]:r.get("notes","") for r in packet["records"]})
        if not all(isinstance(t,str) for t in notes[-1].values()):
            raise ValueError("Invalid notes")
    a,b = ratings
    if a.keys() != b.keys() or a.keys() != items.keys():
        raise ValueError("Missing or mismatched labels")
    run = "claims-" + text_hash(json.dumps([digest(p) for p in paths]))
    todo = sorted((h for h in a if pending(a[h],b[h])),key=lambda h:text_hash(run+h))
    public = dict(run=run,names=NAMES,
                  choices={k:[v for v in vals if v!="Unsure"] for k,vals in FIELDS.items()},
                  items=[dict(id=h, **items[h], pending=pending(a[h],b[h]),
                              review_a=a[h],review_b=b[h],notes_a=notes[0][h],notes_b=notes[1][h])
                         for h in todo])
    return summaries(a,b),public,ratings


def metrics(rows,labels):
    from quality_human import outcome
    totals, comparisons, transitions = [], [], []
    for group in ("all","qwen","mistral"):
        cohort = [r for r in rows if group == "all" or r["model"]==group]
        w = weights([{"cluster":r["article"]} for r in cohort])
        draws = {}
        for method in cohort[0]["decisions"]:
            v = np.array([outcome(r,method,labels) for r in cohort],dtype=int)
            n, bad, joint, plus, complete, coherent, useful, added = map(int,v.sum(0))
            added_bad = int(v[:,1] @ v[:,7])
            totals.append(dict(group=group, policy=method, inputs=len(cohort), returned=n,
                coverage=n/len(cohort), unsupported=bad, unsupported_share=bad/n if n else None,
                added=added, added_bad=added_bad, added_risk=added_bad/added if added else None,
                complete=complete, coherent=coherent, useful=useful, joint=joint,
                joint_per_input=joint/len(cohort), joint_useful=plus,
                joint_useful_per_input=plus/len(cohort)))
            values = w @ v
            count = w.sum(1)
            with np.errstate(invalid="ignore",divide="ignore"):
                draws[method] = dict(joint_per_input=values[:,2]/count,
                    joint_useful_per_input=values[:,3]/count,coverage=values[:,0]/count,
                    unsupported_share=values[:,1]/values[:,0])
        for suffix in ("","_natural","_length_gate"):
            left = "verified"+suffix
            for alt in ("quality","first","ranked"):
                right = alt+suffix
                if right not in draws:
                    continue
                for field, score in draws[left].items():
                    delta = score - draws[right][field]
                    valid = delta[np.isfinite(delta)]
                    stats = (interval(valid) if np.isfinite(delta[0]) and len(valid)>1
                             else dict(estimate=None,lo=None,hi=None))
                    comparisons.append(dict(group=group,policy=left,reference=right,metric=field,
                        valid_draws=int(np.isfinite(delta[1:]).sum()),**stats))
        for status in ("fallback","kept_extension","opening_failed"):
            subset = [r for r in cohort if r["verification"]==status and r["quality_extension"]]
            for field in ("supported","complete","coherent","joint","joint_useful"):
                pairs=[]
                for r in subset:
                    q = r["outputs"]["quality"]
                    first = r["outputs"].get("first")
                    if first:
                        pairs.append((indicators(labels[q])[field],indicators(labels[first])[field]))
                transitions.append(dict(group=group,action=status,metric=field,inputs=len(subset),
                    paired=len(pairs),both=sum(a and b for a,b in pairs),
                    extension_only=sum(a and not b for a,b in pairs),
                    opening_only=sum(b and not a for a,b in pairs),
                    neither=sum(not(a or b) for a,b in pairs)))
    return totals, comparisons, transitions


def main():
    from quality_common import guard
    from quality_compare import csvfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", nargs=2, type=Path)
    parser.add_argument("--resolved", type=Path)
    args = parser.parse_args()
    hashes = {str(p):digest(p) for p in args.reviews}
    stats, public, labels = paired(args.reviews)
    dest = OUT/("human-"+public["run"][7:19])
    if not dest.exists():
        with TemporaryDirectory(dir=OUT) as tmp:
            d = Path(tmp)
            save(d/"agreement.json",stats)
            if public["items"]:
                template = (REPO/"revision_adjudicate.html").read_text()
                template = template.replace("revision-resolved.json","claims-resolved.json").replace(
                    "revision-adjudication-draft.json","claims-adjudication-draft.json")
                (d/"Adjudicator.html").write_text(template.replace(
                    "__DATA__",json.dumps(public,ensure_ascii=True).replace("<","\\u003c")))
                with (d/"disagreements.csv").open("x",newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["case","dimension","A","B"])
                    for j,r in enumerate(public["items"],1):
                        for k in r["pending"]:
                            writer.writerow([j,NAMES[k],r["review_a"][k],r["review_b"][k]])
            save(d/"checksums.json",{**hashes,**{str(dest/p.name):digest(p) for p in d.iterdir()}})
            d.rename(dest)
    check(load(dest/"checksums.json"))
    check(hashes)
    if stats!=load(dest/"agreement.json"):
        raise ValueError("Changed agreement")
    if public["items"] and not args.resolved:
        print("Pending",stats["pending_items"],"cases",stats["pending_fields"],"ratings",dest)
        return
    if args.resolved:
        hashes[str(args.resolved)] = digest(args.resolved)
    chosen = load(args.resolved) if args.resolved else dict(run=public["run"],records=[])
    ratings = validate(chosen,public,labels)
    results = metrics(load(RESULT/"ledger.json"),ratings)
    if (dest/"final").exists():
        raise FileExistsError("Already evaluated")
    with TemporaryDirectory(dir=dest) as tmp:
        d = Path(tmp)
        save(d/"labels.json",ratings)
        save(d/"inputs.json",hashes)
        for name,rows in zip(["outcomes","paired","transitions"],results,strict=True):
            csvfile(d/(name+".csv"),rows)
        check(hashes)
        guard()
        d.rename(dest/"final")
    print(dest/"final")


if __name__ == "__main__":
    activate()
    main()
