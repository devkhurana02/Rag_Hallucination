"""Check the opening study's pre-adjudication results and estimate agreement uncertainty.

Use the archived standalone reviewer forms to reconstruct answer alignment without
using the private alias mapping. No adjudicated labels are read or written.
"""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import sys
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from hhem_predict import load, check
from opening_study import OUT, ROOT
from revision_adjudicate import NAMES
from revision_policy import fingerprint
from revision_review import FIELDS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def packet(path):
    return json.loads(path.read_text().split('id="dataset">')[1].split('</script>')[0])


def verify_forms(folder):
    check(load(OUT/"completed_checksums.json"))
    check(load(folder/"checksums.json"))
    gold = load(OUT/"results/items.json")
    stats = load(folder/"agreement.json")
    reviews = []
    for slot in "AB":
        src = packet(OUT/"review"/f"Reviewer_{slot}.html")
        export = load(OUT/"review"/f"opening-{slot}.json")
        require(src["run"] == export["run"] and src["slot"] == slot, "Wrong run")
        alias = {item["id"]:fingerprint(item) for item in src["items"]}
        require(len(alias)==len(src["items"])==len(gold) and set(alias.values())==gold.keys(),
                "Form does not match archived items")
        require(Counter(x["id"] for x in export["records"])==Counter(alias.keys()), "Review IDs")
        reviews.append({alias[r["id"]]:r for r in export["records"]})
    a,b = reviews
    disputes = {}
    for h in gold:
        for k,choices in FIELDS.items():
            require(a[h][k] in choices and b[h][k] in choices, "Invalid rating")
            if a[h][k]!=b[h][k] or a[h][k]=="Unsure":
                disputes.setdefault(h,[]).append(k)
    form = packet(folder/"Adjudicator.html")
    require(Counter(x["id"] for x in form["items"])==Counter(disputes.keys()),"Case coverage")
    index = []
    for i,entry in enumerate(form["items"],1):
        h=entry["id"]
        require(entry["pending"]==disputes[h] and fingerprint(entry)==h,"Case text or fields")
        for side,r in zip("ab",reviews,strict=True):
            require(entry["review_"+side]=={k:r[h][k] for k in FIELDS} and
                    entry["notes_"+side]==r[h].get("notes",""),"Misaligned rating or note")
        index.extend([str(i),NAMES[k],a[h][k],b[h][k]] for k in disputes[h])
    with (folder/"disagreements.csv").open(newline="") as f:
        require(list(csv.reader(f))==[["case","dimension","A","B"],*index], "CSV mismatch")
    require(len(index)==stats["pending_fields"] and len(disputes)==stats["pending_items"],
            "Dispute totals differ")
    require(len(gold)==stats["items"] and sum(a[h][k]==b[h][k] for h in gold for k in FIELDS)
            ==stats["matches"],"Disagreement totals differ")
    return gold,stats,reviews,disputes


def confidence_intervals(gold,stats,reviews,draws=5000,seed=42):
    article={(s["question"],s["context"]):s["article"] for s in load(ROOT/"sources.json")}
    groups,idx=np.unique([article[t["question"],t["context"]] for t in gold.values()],
                         return_inverse=True)
    n=len(groups)
    require(len(article)==n==stats["questions"],"Cluster mismatch")
    weights=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=draws)
    data=[]
    for k,options in FIELDS.items():
        a,b=([r[h][k] for h in gold] for r in reviews)
        raw=stats["fields"][k]
        require(confusion_matrix(a,b,labels=options).tolist()==raw["matrix"],"Cross-tab mismatch")
        require(math.isclose(cohen_kappa_score(a,b),raw["kappa"],abs_tol=1e-12),"Kappa mismatch")
        size=len(options)
        counts=np.zeros((n,size,size),dtype=np.int64)
        for g,x,y in zip(idx,a,b,strict=True):
            counts[g,options.index(x),options.index(y)]+=1
        boot=(weights@counts.reshape(n,-1)).reshape(draws,size,size)
        total=boot.sum((1,2))
        agreement=boot.trace(axis1=1,axis2=2)/total
        chance=(boot.sum(1)*boot.sum(2)).sum(1)/(total**2)
        valid=chance<1
        kappa=(agreement[valid]-chance[valid])/(1-chance[valid])
        lo,hi=np.percentile(agreement,[2.5,97.5])
        klo,khi=np.percentile(kappa,[2.5,97.5])
        data.append([NAMES[k],len(a),raw["matches"],raw["pending"],raw["agreement"],lo,hi,
                     raw["kappa"],klo,khi,n,draws,int(valid.sum()),seed])
    return data


def main(folder):
    gold,stats,reviews,disputes=verify_forms(folder)
    print("Answers requiring adjudication by number of disputed fields",
          dict(Counter(map(len,disputes.values()))))
    print("Questions affected",len({gold[h]["question"] for h in disputes}))
    results=confidence_intervals(gold,stats,reviews)
    for row in results:
        print(row[0],"agreement and kappa with 95% intervals",*(round(v,4) for v in row[4:10]))
    with TemporaryDirectory() as temp:
        csvfile=Path(temp)/"agreement_intervals.csv"
        with csvfile.open("x",newline="") as f:
            w=csv.writer(f)
            w.writerow(["dimension","answers","matches","to_resolve","agreement","agreement_lo95",
                        "agreement_hi95","cohen_kappa","kappa_lo95","kappa_hi95","articles",
                        "article_bootstrap_draws","valid_kappa_draws","seed"])
            w.writerows(results)
        target=folder/csvfile.name
        if target.exists():
            require(target.read_bytes()==csvfile.read_bytes(),"Existing intervals differ")
        else:
            with target.open("xb") as f:
                f.write(csvfile.read_bytes())


if __name__=="__main__":
    main(Path(sys.argv[1]))
