"""Run the pre-specified opening and extension probes in a separate archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from opening_study import activate, OUT, ROOT
from hhem_predict import text_hash, load, save, digest, lines, check
from verify_claims import verification_inputs, adjudge
from verify_no_example import prompt, generate, clean
from revision_policy import fingerprint, policies
from opening_policy import CUTS, choose_all, key

BASE = OUT/"comparison"
PROBES = OUT/"probes"
RESULT = OUT/"results"
BLOCKS = ("extension", "opening", "tail")


def job(background, sentence, source):
    msg = prompt(background, sentence)
    return dict(opening=background, extra=sentence, prompt=msg,
                prompt_hash=text_hash(msg), original=source)


def tasks():
    from quality_common import guard, verify_stage
    guard()
    for name in ("qwen","mistral","qwen_inference","mistral_inference","comparison"):
        verify_stage(name)
    for setting,cut in CUTS.items():
        if policies()[0]["rules"]["global"]["all"][setting]["cut"] != cut:
            raise ValueError("Unexpected confidence boundary")
    rows=load(BASE/"ledger.json")
    items=load(BASE/"items.json")
    actions={key(x):x for m in ("qwen","mistral") for x in load(OUT/m/"actions.json")}
    blocks={name:{} for name in BLOCKS}
    openings={}
    for r in rows:
        a=actions[key(r)]
        k="/".join(key(r))
        h=r["outputs"]["original"]
        if a["original"]!=h:
            raise ValueError("Changed draft")
        source=items[h]
        text=source["response"]
        units=[text[t["start"]:t["end"]] for t in a["units"]]
        first=units[0]
        t=dict(source,response=first)
        first_id=fingerprint(t)
        if first_id in items and items[first_id]!=t:
            raise ValueError("Text collision")
        openings[k]=first_id
        items[first_id]=t
        blocks["opening"][k]=job("",first,h)
        if r["quality_extension"]:
            ids=a["quality"]["indices"]
            extra=units[ids[1]]
            if first+" "+extra!=items[r["outputs"]["quality"]]["response"]:
                raise ValueError("Extension mismatch")
            blocks["extension"][k]=job(first,extra,h)
        if r["base"]:
            for i in range(1,len(units)):
                blocks["tail"][k+"/"+str(i)]=job(" ".join(units[:i]),units[i],h)
    return rows,items,actions,blocks,openings


def extract():
    from quality_common import lock
    blocks=tasks()[3]
    PROBES.mkdir(exist_ok=True)
    target=PROBES/"raw.json"
    if target.exists():
        raise FileExistsError(target)
    outputs={}
    for name,jobs in blocks.items():
        print("Splitting",name,len(jobs),flush=True)
        outputs[name]=generate(jobs,PROBES/name) if jobs else []
    save(target,outputs)
    lock("extraction",[OUT/"comparison.lock.json",target,*sorted(PROBES.glob("*/*.json"))])


def probes():
    from quality_common import verify_stage
    verify_stage("extraction")
    rows,items,actions,blocks,openings=tasks()
    raw=load(PROBES/"raw.json")
    jobs,records,removed={},[],{}
    for name,block in blocks.items():
        cleaned,echo=clean(block,raw[name])
        for k,data in block.items():
            jobs[name+"/"+k]=data
        for r in cleaned:
            records.append(dict(r,key=name+"/"+r["key"]))
        removed.update({name+"/"+k:v for k,v in echo.items()})
    specs,hhem,lettuce=verification_inputs(jobs,records,items)
    for k,v in specs.items():
        v["echoes"]=removed.get(k,[])
    return rows,items,actions,openings,specs,hhem,lettuce


def score(device):
    from quality_common import lock
    from quality_infer import isolated, cleanup
    import revision_claims as hh
    import revision_recheck as ld
    *_, hhem,lettuce=probes()
    if (OUT/"scores.lock.json").exists():
        raise FileExistsError("Scores already locked")
    with isolated(PROBES):
        scores=(hh.get_cache("hhem") if (PROBES/"hhem.lock.json").exists()
                else hh.score_unique(hhem,{},"hhem",device))
        if scores.keys()!=hhem.keys():
            raise ValueError("HHEM mismatch")
        cleanup()
        ld.lettuce(lettuce,device)
    lock("scores",[OUT/"extraction.lock.json",*sorted(PROBES.glob("*.json*"))])


def replay():
    from quality_common import verify_stage
    verify_stage("scores")
    rows,items,actions,openings,specs,hhem,lettuce=probes()
    results=[]
    for name,refs in (("hhem",hhem),("lettuce",lettuce)):
        check(load(PROBES/(name+".lock.json")))
        values=list(lines(PROBES/(name+".jsonl")))
        by_hash={r["sha256"]:r for r in values}
        if by_hash.keys()!=refs.keys() or len(values)!=len(refs):
            raise ValueError("Score key mismatch")
        results.append(by_hash)
    decisions=adjudge(specs,*results)
    by_block={b:{} for b in BLOCKS}
    for k,v in decisions.items():
        b,key_id=k.split("/",1)
        by_block[b][key_id]=v
    kinds={s["id"]:("how_why" if s["stratum"]<=1 else "what")
           for s in load(ROOT/"sources.json")}
    ledger=choose_all(rows,actions,by_block["extension"],by_block["opening"],
                      by_block["tail"],items,openings,kinds)
    # Include each distinct original, eligible edit and exact opening. Opening
    # ratings also cover abstentions for false-rejection analysis.
    union={h for r in rows for h in r["outputs"].values()} | set(openings.values())
    if union!=set(items) or not {x for r in ledger for x in r["decisions"].values() if x}<=union:
        raise ValueError("Review union mismatch")
    return ledger,items,by_block


def finish():
    from quality_common import guard,lock
    if RESULT.exists():
        raise FileExistsError(RESULT)
    rows,items,checks=replay()
    with TemporaryDirectory(dir=OUT) as tmp:
        d=Path(tmp)
        for filename,data in (("ledger",rows),("items",items),("checks",checks)):
            save(d/(filename+".json"),data)
        guard()
        d.rename(RESULT)
    lock("results",[OUT/"scores.lock.json",*sorted(RESULT.iterdir())])
    print(len(rows),"inputs",len(items),"unique review cases")


if __name__=="__main__":
    activate()
    stage=sys.argv[1]
    if stage=="extract":
        extract()
    elif stage=="score":
        score(sys.argv[2] if len(sys.argv)>2 else "mps")
    elif stage=="finish":
        finish()
    else:
        raise ValueError(stage)
