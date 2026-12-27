"""Balanced deterministic sampling, excluding both earlier project datasets."""
from verbosity_sources import ROOT, nearest, norm, h, read, re, Path, json
from collections import Counter

DEV = Path("data/calibration400")
OUT = Path("reports/calibration400")


def select():
    pilot = json.loads((ROOT/"sources.json").read_text())
    old = {r["source_id"]:r for s in ["train","test"] for r in read(Path(f"data/{s}.jsonl"))}
    assert len(old)==989 and len(pilot)==32
    candidates=[]
    for article in json.loads((ROOT/"dev-v1.1.json").read_text())["data"]:
        for p in article["paragraphs"]:
            text=p["context"]
            if not 110<=len(text.split())<=205:
                continue
            for qa in p["qas"]:
                q=qa["question"].strip()
                if q.endswith("?") and 5<=len(q.split())<=25 and re.match(
                    r"^(why |how (did|do|does|is|are|was|were|can|has|have) )",q,re.I):
                    candidates.append(dict(id=qa["id"],question=q,context=text,article=article["title"],evidence_hash=h(text)))
    for field,cut in [('question',.75),('context',.65)]:
        prior=[s for r in old.values() for s in re.split('passage [123]:',r[field]) if s.strip()]+[r[field] for r in pilot]
        for r,v in zip(candidates,nearest(candidates,field,prior)):
            r['max_'+field+'_similarity']=float(v)
        candidates=[r for r in candidates if r['max_'+field+'_similarity']<cut]
    ranked=sorted(candidates,key=lambda r:h('calibration400-v1/'+r['id']))
    counts=Counter()
    picked=[]
    for level in range(100):
        for r in ranked:
            if counts[r['article']]!=level or any(norm(r[k])==norm(x[k]) for x in picked for k in ['context','question']):
                continue
            picked.append(r)
            counts[r['article']]+=1
            if len(picked)==100:
                print(len(ranked),len(counts),max(counts.values()))
                return picked
    raise ValueError(len(picked))


if __name__=='__main__':
    rows=select()
    DEV.mkdir(exist_ok=True)
    with (DEV/'sources.json').open('x') as f:
        json.dump(rows,f,indent=2)
