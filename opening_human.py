"""Validate independent exports, build an adjudicator, and score only after resolution."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from opening_study import activate, OUT, REPO
from opening_review import REVIEW, audit
from opening_pipeline import RESULT
from hhem_predict import save, load, check, digest, text_hash
from revision_review import decode, FIELDS
from revision_adjudicate import summaries, pending, NAMES, validate, report
from revision_human import indicators, weights, interval


def paired(paths):
    from quality_common import guard, verify_stage
    guard()
    check(load(OUT/"completed_checksums.json"))
    for stage in ("qwen","mistral","qwen_inference","mistral_inference","comparison",
                  "extraction","scores","results","review"):
        verify_stage(stage)
    items = load(RESULT/"items.json")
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
    run = "opening-" + text_hash(json.dumps([digest(p) for p in paths]))
    todo = sorted((h for h in a if pending(a[h],b[h])),key=lambda h:text_hash(run+h))
    public = dict(run=run,names=NAMES,
                  choices={k:[v for v in vals if v!="Unsure"] for k,vals in FIELDS.items()},
                  items=[dict(id=h, **items[h], pending=pending(a[h],b[h]),
                              review_a=a[h],review_b=b[h],notes_a=notes[0][h],notes_b=notes[1][h])
                         for h in todo])
    stats = summaries(a,b)
    stats["questions"] = len({t["question"] for t in items.values()})
    return stats,public,ratings


def metrics(rows,labels):
    from quality_human import outcome
    totals, comparisons, transitions, tradeoffs = [], [], [], []
    for group in ("all","qwen","mistral","how_why","what"):
        cohort = [r for r in rows if group in ("all",r["model"],r["question_family"])]
        if not cohort:
            continue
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
        for left, references in [
            ("adaptive", ["verified","quality","first","ranked"]),
            ("adaptive_natural",["verified_natural","quality_natural","first_natural",
                                "ranked_natural","verified_length_gate","fixed","strict",
                                "opening_only_check","claims_only"]),
            ("opening_only_check",["verified_natural"]),
        ]:
            for right in references:
                outcomes = []
                for r in cohort:
                    a, b = (outcome(r,method,labels) for method in (left,right))
                    outcomes.append((r["decisions"][left] != r["decisions"][right],a,b))
                tradeoffs.append(dict(group=group,policy=left,reference=right,
                    inputs=len(cohort), changed=sum(diff for diff,_,_ in outcomes),
                    joint_gained=sum(int(a[2]>b[2]) for _,a,b in outcomes),
                    joint_lost=sum(int(a[2]<b[2]) for _,a,b in outcomes),
                    unsupported_avoided=sum(int(a[1]<b[1]) for _,a,b in outcomes),
                    unsupported_added=sum(int(a[1]>b[1]) for _,a,b in outcomes),
                    useful_gained=sum(int(a[3]>b[3]) for _,a,b in outcomes),
                    useful_lost=sum(int(a[3]<b[3]) for _,a,b in outcomes)))
                for field, score in draws[left].items():
                    delta = score - draws[right][field]
                    valid = delta[np.isfinite(delta)]
                    stats = (interval(valid) if np.isfinite(delta[0]) and len(valid)>1
                             else dict(estimate=None,lo=None,hi=None))
                    comparisons.append(dict(group=group,policy=left,reference=right,metric=field,
                        valid_draws=int(np.isfinite(delta[1:]).sum()),**stats))
        for status in sorted({r["route"]["action"] for r in cohort}):
            selected=[r for r in cohort if r["route"]["action"]==status]
            for name in ("opening","verified_natural","adaptive_natural"):
                ids=[r["opening_id"] if name=="opening" else r["decisions"][name]
                     for r in selected]
                values=[indicators(labels[h]) for h in ids if h]
                transitions.append(dict(group=group,action=status, version=name,
                    inputs=len(selected), scored=len(values),
                    **{k:sum(v[k] for v in values) for k in
                       ("supported","complete","coherent","joint","joint_useful")}))
    return totals, comparisons, transitions, tradeoffs


def opening_diagnostics(rows,labels,checks):
    """Exploratory, mutually exclusive reasons among previously offered answers."""
    groups = {}
    for r in rows:
        previous = r["decisions"]["verified_natural"]
        if not previous:
            continue
        v = checks["opening"][r["model"]+"/"+r["id"]]
        if v["passed"]:
            reason = "passed"
        elif v["reasons"] == ["local_hhem"]:
            reason = "local_hhem_only"
        elif "local_hhem" in v["reasons"]:
            reason = "local_hhem_and_other"
        else:
            reason = "other_failure"
        for g in ("all", r["model"], r["question_family"]):
            for name,h in (("opening",r["opening_id"]),("previous",previous)):
                groups.setdefault((g,reason,name),[]).append(indicators(labels[h]))
    return [dict(group=g,reason=reason,version=name,inputs=len(values),
                 **{field:sum(v[field] for v in values)
                    for field in ("supported","complete","coherent","joint","joint_useful")})
            for (g,reason,name),values in sorted(groups.items())]


def main():
    from quality_common import guard
    from quality_compare import csvfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", nargs=2, type=Path)
    parser.add_argument("--resolved", type=Path)
    args = parser.parse_args()
    hashes = {str(p):digest(p) for p in args.reviews}
    stats, public, labels = paired(args.reviews)
    dest = OUT/("human-"+public["run"][8:20])
    if not dest.exists():
        with TemporaryDirectory(dir=OUT) as tmp:
            d = Path(tmp)
            save(d/"agreement.json",stats)
            if public["items"]:
                (d/"agreement.md").write_text(report(stats,public).replace(
                    "revision-resolved.json","opening-resolved.json"))
                template = (REPO/"revision_adjudicate.html").read_text()
                template = template.replace("revision-resolved.json","opening-resolved.json").replace(
                    "revision-adjudication-draft.json","opening-adjudication-draft.json")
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
    rows = load(RESULT/"ledger.json")
    results = metrics(rows,ratings)
    if (dest/"final").exists():
        raise FileExistsError("Already evaluated")
    with TemporaryDirectory(dir=dest) as tmp:
        d = Path(tmp)
        save(d/"labels.json",ratings)
        save(d/"inputs.json",hashes)
        for name,table in zip(["outcomes","paired","transitions","tradeoffs"],results,strict=True):
            csvfile(d/(name+".csv"),table)
        comparisons = opening_diagnostics(rows,ratings,load(RESULT/"checks.json"))
        if comparisons:
            csvfile(d/"opening_diagnostics.csv",comparisons)
        check(hashes)
        guard()
        save(d/"checksums.json",{**hashes,**{str(dest/"final"/p.name):digest(p) for p in d.iterdir()}})
        d.rename(dest/"final")
    print(dest/"final")


if __name__ == "__main__":
    activate()
    main()
