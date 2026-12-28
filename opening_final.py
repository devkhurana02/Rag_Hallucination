"""Verify adjudication, recompute results from exact texts and derive aggregate tables.

Run with the private final directory as the first argument. This never calls a model
or edits a frozen policy. Repeated runs verify that existing tables are identical.
"""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from hhem_predict import check, load
from quality_final import flags, rates, same_values, interval
from research_audit import OPEN, ARMS, require, table
from research_agreement import verify_forms, packet
from revision_review import FIELDS

GROUPS = ("all","qwen","mistral","how_why","what")
LABELS = ("joint_per_input","joint_useful_per_input","coverage","unsupported_share")


def recover(final):
    """Reconstruct the ratings using the original forms, without the private key."""
    check(load(final/"checksums.json"))
    check(load(OPEN/"prior.json"))
    items, stats, reviews, disputes = verify_forms(final.parent)
    src=packet(final.parent/"Adjudicator.html")
    export=load(final.parent/"opening-resolved.json")
    require(src["run"]==export["run"],"Resolution from another run")
    records=export["records"]
    require(Counter(x["id"] for x in records)==Counter(disputes.keys()),"Dispute mismatch")
    a,b=reviews
    y={h:{k:a[h][k] for k in FIELDS} for h in items}
    decisions=Counter()
    for r in records:
        h=r["id"]
        for k in disputes[h]:
            v=r["resolution"][k]
            require(v in FIELDS[k] and v!="Unsure","Unresolved judgment")
            y[h][k]=v
            choice="both" if a[h][k]==b[h][k]==v else "a" if a[h][k]==v else "b" if b[h][k]==v else "other"
            decisions[k,choice]+=1
        require(y[h]==r["resolution"],"A previously agreed field changed")
    require(sum(decisions.values())==stats["pending_fields"],"Incomplete judgment count")
    require(y==load(final/"labels.json"),"Final label mismatch")
    return items, {"A":a,"B":b,"adjudicated":y}, [
        dict(dimension=k,**{j:decisions[k,j] for j in ("a","b","both","other")}) for k in FIELDS]


def draws_for(rows, group):
    articles,ix,counts=np.unique([r["article"] for r in rows],return_inverse=True,return_counts=True)
    n=len(articles)
    require(np.all(counts==(1 if group in ("qwen","mistral") else 2)), "Unpaired articles")
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
    return np.vstack([np.ones(n,dtype=int),w])[:,ix]


def selection(rows, labels, ref):
    """Partition policy differences into changes of text and changes of selection."""
    result=defaultdict(Counter)
    for r in rows:
        left,right=[r["decisions"][m] for m in ("adaptive",ref)]
        kind=("both_withheld" if not left and not right else "adaptive_only" if not right else
              "reference_only" if not left else "same_text" if left==right else "different_text")
        ct=result[kind]
        ct["inputs"]+=1
        for side,h in [("adaptive",left),("reference",right)]:
            if h:
                x=flags(labels[h])
                ct[side+"_pass"]+=x["joint"]
                ct[side+"_unsupported"]+=not x["supported"]
                ct[side+"_explanation"]+=x["joint_useful"]
    return [dict(reference=ref,subset=k,inputs=v["inputs"],
                 **{s+"_"+field:v[s+"_"+field] for s in ("adaptive","reference")
                    for field in ("pass","unsupported","explanation")})
            for k,v in sorted(result.items())]


def selected(h,labels):
    if not h:
        return False,False,False
    x=flags(labels[h])
    return x["joint"], not x["supported"],x["joint_useful"]


def audit(final):
    items, raters, decisions=recover(final)
    labels=raters["adjudicated"]
    rows=load(OPEN/"results/ledger.json")
    checks=load(OPEN/"results/checks.json")["opening"]
    data={k:table(final/(k+".csv")) for k in
          ("outcomes","paired","tradeoffs","transitions","opening_diagnostics")}
    totals={(x["group"],x["policy"]):x for x in data["outcomes"]}
    coverage={(x["group"],x["policy"]):x for x in table(OPEN/"results/coverage.csv")}
    require(totals.keys()==coverage.keys() and len(totals)==len(data["outcomes"])==90,
            "Unexpected policy table")
    out={"adjudications":decisions,"intervals":[],"sensitivity":[],"selection":[],"matched":[]}
    seen=Counter()
    for g in GROUPS:
        cohort=[r for r in rows if g=="all" or g in (r["model"],r["question_family"])]
        w=draws_for(cohort,g)
        values={}
        for method in cohort[0]["decisions"]:
            counts,series=rates(cohort,labels,method,w)
            counts["returned"]=counts.pop("released")
            saved=totals[g,method]
            same_values(saved,dict(inputs=len(cohort),**counts,
                        **{k:v[0] if np.isfinite(v[0]) else None for k,v in series.items()}))
            require(saved["returned"]==coverage[g,method]["returned"],"Frozen subset changed")
            values[method]=series
            for m,v in series.items():
                out["intervals"].append(dict(group=g,policy=method,metric=m,**interval(v)))
        if g in GROUPS[:3]:
            require(len({totals[g,m]["returned"] for m in ARMS})==1,"Unequal matched counts")
        for m in ARMS:
            for name,y in raters.items():
                counts,_=rates(cohort,y,m,w[:1])
                out["sensitivity"].append(dict(group=g,policy=m,ratings=name,**counts))
            cover=coverage[g,m]
            released=[(r,r["decisions"][m]) for r in cohort if r["decisions"][m]]
            reached={r["id"] for r,h in released}
            passed={r["id"] for r,h in released if flags(labels[h])["joint"]}
            lengths=[len(items[h]["response"].split()) for r,h in released]
            same_values(cover,dict(distinct_questions=len(reached),median_words=np.median(lengths),
                opening_alone=sum(h==r["opening_id"] for r,h in released)))
            out["matched"].append(dict(**totals[g,m],questions_reached=len(reached),
                questions_with_pass=len(passed),median_words=cover["median_words"],
                opening_alone=cover["opening_alone"],requested_length=cover["requested_length"]))
        for m in (*ARMS[1:],"verified_natural","fixed","strict"):
            for record in selection(cohort,labels,m):
                out["selection"].append(dict(group=g,**record))
        for p in data["paired"]:
            if p["group"]!=g:
                continue
            k=p["metric"]
            require(k in LABELS,"Unknown endpoint")
            diff=values[p["policy"]][k]-values[p["reference"]][k]
            same_values(p,interval(diff))
            seen["paired"]+=1
        for p in data["tradeoffs"]:
            if p["group"]!=g:
                continue
            choices=[(r["decisions"][p["policy"]],r["decisions"][p["reference"]]) for r in cohort]
            deltas=np.array([np.subtract(np.array(selected(l,labels),dtype=int),
                                         np.array(selected(r,labels),dtype=int)) for l,r in choices])
            same_values(p,dict(inputs=len(cohort),changed=sum(l!=r for l,r in choices),
                        joint_gained=sum(deltas[:,0]>0),joint_lost=sum(deltas[:,0]<0),
                        unsupported_avoided=sum(deltas[:,1]<0),unsupported_added=sum(deltas[:,1]>0),
                        useful_gained=sum(deltas[:,2]>0),useful_lost=sum(deltas[:,2]<0)))
            seen["tradeoffs"]+=1
        for name in ("transitions","opening_diagnostics"):
            for p in data[name]:
                if p["group"]!=g:
                    continue
                if name=="transitions":
                    subset=[r for r in cohort if r["route"]["action"]==p["action"]]
                else:
                    subset=[]
                    for r in cohort:
                        reasons=set(checks[r["model"]+"/"+r["id"]]["reasons"])
                        cat=("passed" if not reasons else "local_hhem_only" if reasons=={"local_hhem"}
                             else "local_hhem_and_other" if "local_hhem" in reasons else "other_failure")
                        if r["decisions"]["verified_natural"] and cat==p["reason"]:
                            subset.append(r)
                version=p["version"]
                ids=[r["opening_id"] if version=="opening" else
                     r["decisions"]["verified_natural" if version=="previous" else version]
                     for r in subset]
                indicators=[flags(labels[h]) for h in ids if h]
                if "scored" in p:
                    same_values(p,{"scored":len(indicators)})
                same_values(p,dict(inputs=len(subset),**{k:sum(x[k] for x in indicators)
                        for k in ("supported","complete","coherent","joint","joint_useful")}))
                seen[name]+=1
    require(seen["paired"]==280 and seen["tradeoffs"]==70,"Incomplete paired comparisons")
    for k,n in seen.items():
        require(n==len(data[k]),"Unchecked rows in "+k)
    return out


def main(final):
    results=audit(final)
    target=final/"supplement"
    with TemporaryDirectory(dir=final) as tmp:
        d=Path(tmp)
        for key,rows in results.items():
            p=d/(key+".csv")
            with p.open("x",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            if target.exists():
                require(p.read_bytes()==(target/p.name).read_bytes(),p.name+" changed")
        if not target.exists():
            d.rename(target)
    print("Verified form alignment, resolutions, 90 policy rows, 280 paired estimates, "
          "70 gain/loss comparisons, transitions and local checks.")
    print({k:len(v) for k,v in results.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]))
