"""Recompute study metrics and diagnose corrected claim verification on frozen outputs.

Run from the private workspace with the final directory as the argument.
New tables contain aggregate counts only. No settings are fitted here.
"""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from verify_study import activate, OUT
from verify_no_example import BASE, RESULT, replay
from verify_policy import ARMS
from verify_review import REVIEW
from hhem_predict import check, load
from revision_policy import fingerprint
from revision_review import FIELDS
from revision_snapshot import verify


def recover(folder, items):
    """Match by displayed content independently of the private review key."""
    from quality_final import packet
    sides = {}
    for slot in "AB":
        form = packet(REVIEW / f"Reviewer_{slot}.html")
        export = load(REVIEW / f"claims-{slot}.json")
        assert form["run"] == export["run"] and form["slot"] == slot
        aliases = {t["id"]: fingerprint(t) for t in form["items"]}
        assert Counter(r["id"] for r in export["records"]) == Counter(aliases.keys())
        sides[slot] = {aliases[r["id"]]: {k:r[k] for k in FIELDS} for r in export["records"]}
        assert len(aliases) == len(items) and sides[slot].keys() == items.keys()
    a, b = sides.values()
    public = packet(folder / "Adjudicator.html")
    resolved = load(folder / "claims-resolved.json")
    assert public["run"] == resolved["run"]
    todo = {h: [k for k in FIELDS if a[h][k] != b[h][k] or a[h][k] == "Unsure"] for h in a}
    cases = {h for h in todo if todo[h]}
    assert Counter(r["id"] for r in resolved["records"]) == Counter(cases)
    assert {r["id"]:r["pending"] for r in public["items"]} == {h:todo[h] for h in cases}
    merged = {h:dict(r) for h,r in a.items()}
    for record in resolved["records"]:
        h = record["id"]
        for k in todo[h]:
            v = record["resolution"][k]
            assert v in FIELDS[k] and v != "Unsure"
            merged[h][k] = v
        assert merged[h] == record["resolution"]
    return dict(**sides, adjudicated=merged)


def claim_only(row, checks):
    if row["verification"] != "fallback":
        return False
    c = checks[row["model"] + "/" + row["id"]]
    return (not c["issues"] and not c["sentence"]["failed"]
            and any(t["failed"] for t in c["claims"]))


def diagnose(rows, labels, checks, group):
    from quality_final import flags
    for status in ("original","opening_only","kept_extension","fallback","opening_failed",
                   "claim_only_fallback","other_fallback"):
        if status in ("claim_only_fallback", "other_fallback"):
            subset = [r for r in rows if r["verification"] == "fallback" and
                      claim_only(r, checks) == (status == "claim_only_fallback")]
        else:
            subset = [r for r in rows if r["verification"] == status]
        for method in ("first", "quality", "verified"):
            values = []
            for row in subset:
                h = (row["decisions"]["verified_natural"] if method == "verified"
                     else row["outputs"].get(method))
                if h:
                    values.append(flags(labels[h]))
            yield dict(group=group, action=status, version=method, inputs=len(subset),
                       scored=len(values), **{k:sum(t[k] for t in values)
                       for k in ("supported","complete","coherent","joint","joint_useful")})


def policy_overlap(rows, labels, other, group):
    from quality_final import flags
    counts = Counter()
    for row in rows:
        x,y = (row["decisions"][arm] for arm in ("verified",other))
        link = ("neither" if not (x or y) else "identical" if x==y else
                "different" if x and y else "verified_only" if x else "reference_only")
        counts[link,"n"] += 1
        for side,h in (("verified",x),("reference",y)):
            if h:
                for k,v in flags(labels[h]).items():
                    counts[link, side+"_"+k] += int(v)
    for link in ("identical","different","verified_only","reference_only","neither"):
        yield dict(group=group, comparison=other, subset=link, inputs=counts[link,"n"],
                   **{side+"_"+k:counts[link,side+"_"+k] for side in ("verified","reference")
                      for k in ("supported","joint","joint_useful")})


def audit(final):
    from quality_compare import assemble
    from quality_final import rates, table, interval, same_values, ranking_pool, flags
    from quality_common import guard, verify_stage
    guard()
    verify()
    for p in (OUT/"completed_checksums.json",final.parent/"checksums.json",
              final.parent/"audit_checksums.json",final/"inputs.json"):
        check(load(p))
    verify_stage("clean_results")
    verify_stage("review")
    baseline, items = assemble()
    assert baseline == load(BASE/"ledger.json") and items == load(BASE/"items.json")
    ledger, checks, *_ = replay()
    assert ledger == load(RESULT/"ledger.json") and checks == load(RESULT/"checks.json")
    ratings = recover(final.parent, items)
    labels = ratings["adjudicated"]
    assert labels == load(final/"labels.json")
    scores = {(r["group"],r["policy"]):r for r in table(final/"outcomes.csv")}
    pairs = table(final/"paired.csv")
    transitions = table(final/"transitions.csv")
    assert (len(scores),len(pairs),len(transitions)) == (36,96,45)
    records = {k:[] for k in ("intervals", "sensitivity", "overlap", "actions", "claim_check")}
    records["ranking_pool"] = ranking_pool(ledger, labels)
    for group in ("all","qwen","mistral"):
        rows=[r for r in ledger if group=="all" or r["model"]==group]
        groups, idx, sizes = np.unique([r["article"] for r in rows],
                                       return_inverse=True, return_counts=True)
        assert len(groups)==100 and np.all(sizes==(2 if group=="all" else 1))
        w=np.random.default_rng(42).multinomial(100,np.full(100,0.01),size=5000)
        draws=np.vstack([np.ones(100,dtype=int),w])[:,idx]
        estimates={}
        for arm in rows[0]["decisions"]:
            counts, series = rates(rows,labels,arm,draws)
            counts["returned"] = counts.pop("released")
            same_values(scores[group,arm],dict(inputs=len(rows),**counts,
                **{k:v[0] if np.isfinite(v[0]) else None for k,v in series.items()}))
            estimates[arm]=series
            for metric,values in series.items():
                records["intervals"].append(dict(group=group,policy=arm,metric=metric,
                                                  **interval(values)))
        for r in pairs:
            if r["group"]==group:
                diff=estimates[r["policy"]][r["metric"]]-estimates[r["reference"]][r["metric"]]
                same_values(r,interval(diff))
        for r in transitions:
            if r["group"]!=group:
                continue
            subset=[x for x in rows if x["quality_extension"] and x["verification"]==r["action"]]
            cells=Counter(tuple(flags(labels[x["outputs"][m]])[r["metric"]]
                                for m in ("quality","first")) for x in subset if "first" in x["outputs"])
            same_values(r,dict(inputs=len(subset),paired=sum(cells.values()),both=cells[1,1],
                                extension_only=cells[1,0],opening_only=cells[0,1],neither=cells[0,0]))
        records["actions"].extend(diagnose(rows,labels,checks,group))
        for arm in ARMS[1:]:
            records["overlap"].extend(policy_overlap(rows,labels,arm,group))
        for arm in ARMS:
            for source, side in ratings.items():
                counts,_=rates(rows,side,arm,draws[:1])
                records["sensitivity"].append(dict(group=group,policy=arm,ratings=source,**counts))
        # Retrospective diagnostic only. Undo exactly the fallbacks triggered solely
        # by individual-claim tests. Hold all other guards and the release set fixed.
        counterfactual=[]
        for r in rows:
            d=r["decisions"]
            alt=d["quality_natural"] if claim_only(r,checks) else d["verified_natural"]
            assert bool(alt)==bool(d["verified_natural"])
            counterfactual.append(dict(r, decisions={"without":alt}))
        _, other=rates(counterfactual,labels,"without",draws)
        for k in ("joint_per_input","joint_useful_per_input","unsupported_share"):
            actual=estimates["verified_natural"][k]
            records["claim_check"].append(dict(group=group,metric=k,with_check=actual[0],
                without_check=other[k][0], **interval(actual-other[k])))
    return records


def main():
    from quality_compare import csvfile
    if not __debug__:
        raise RuntimeError("Run the audit with Python assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final",type=Path)
    dest=parser.parse_args().final
    data=audit(dest)
    folder=dest/"supplement"
    with TemporaryDirectory(dir=dest) as tmp:
        p=Path(tmp)
        for name,rows in data.items():
            csvfile(p/(name+".csv"),rows)
        if folder.exists():
            for f in p.iterdir():
                assert f.read_bytes()==(folder/f.name).read_bytes()
        else:
            p.rename(folder)
    print("Replayed corrected decisions, validated reviewer exports, all 36 policy rows, "
          "96 paired comparisons and 45 transition rows.")


if __name__=="__main__":
    activate()
    main()
