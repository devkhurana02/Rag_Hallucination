"""Correct the demonstration-copy failure. Keep the old run and scoring rules intact."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
import sys

from generate_shift import MODEL, REV
from verify_study import OUT, REPO, activate
from verify_pipeline import BASE, inputs, CAP, BATCH, FREEZE
from verify_claims import verification_inputs, adjudge
from verify_policy import compare, summarize
from hhem_predict import text_hash, save, load, check, lines, digest

CLAIMS = OUT / "clean_claims"
RESULT = OUT / "clean_results"
LOCK = OUT / "correction.lock.json"
PLAN = REPO/"experiments/claim_verify/correction.md"


def prompt(opening, extra):
    return (
        "Background for pronouns only: " + opening +
        "\nTarget sentence: " + extra +
        "\n\nBreak the entire target sentence into a complete list of simple factual claims. "
        "Include ALL of the facts from the target sentence, including the last one. "
        "Split clauses linked by 'and', 'which', 'who', or 'but' into separate statements. "
        "Repeat the specific subject of each fact. Retain every number, relation, negation, "
        "cause and qualifier. Do not add background facts. Use the original wording. "
        "Output a JSON array of strings with one string per fact, and nothing else."
    )


def generate(jobs, folder):
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    from mlx_lm import load as load_model
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    folder.mkdir(parents=True,exist_ok=True)
    model, tok = load_model(snapshot_download(MODEL, revision=REV, local_files_only=True,
                         allow_patterns=["*.json","*.safetensors","*.jinja","*.txt","tokenizer.model"]))
    mx.random.seed(42)
    raw = []
    for i in range(0,len(jobs),BATCH):
        keys=list(jobs)[i:i+BATCH]
        path=folder/f"{i:04}.json"
        if not path.exists():
            texts = [tok.apply_chat_template([dict(role="user",content=jobs[k]["prompt"])],
                     tokenize=False,add_generation_prompt=True,enable_thinking=False) for k in keys]
            batch = batch_generate(model,tok,[tok.encode(t,add_special_tokens=False) for t in texts],
                     max_tokens=CAP,sampler=make_sampler(temp=0),return_token_ids=True)
            records=[dict(key=k,prompt_hash=text_hash(jobs[k]["prompt"]),text=t,
                          capped=len(ids)>=CAP,tokens=len(ids))
                     for k,t,ids in zip(keys,batch.texts,batch.token_ids,strict=True)]
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(records,indent=2))
            tmp.replace(path)
            mx.clear_cache()
        data=load(path)
        if [r["key"] for r in data]!=keys or any(
                r["prompt_hash"]!=text_hash(jobs[r["key"]]["prompt"]) for r in data):
            raise ValueError("Stale or changed batch")
        raw.extend(data)
        print("Split",len(raw),"of",len(jobs),flush=True)
    return raw


def smoke():
    # Artificial data only. No exposure to fresh passages or answers.
    tests = [
        ("A ferry arrived.", "It carried 54 passengers and unloaded cargo."),
        ("The company moved.", "The rent was too high."),
        ("The path is steep.", "Hikers must carry water because the spring dried up."),
        ("The hotel opened.", "The hotel has 40 rooms, which have views of the lake."),
    ]
    tasks = {str(i):dict(prompt=prompt(a,b)) for i,(a,b) in enumerate(tests)}
    with TemporaryDirectory() as tmp:
        for r in generate(tasks,Path(tmp)):
            print(r["text"][:350])


def freeze():
    from quality_common import guard,verify_stage
    guard()
    verify_stage("results")
    files=[PLAN,Path(__file__),FREEZE,OUT/"results.lock.json",OUT/"extraction.lock.json",
           OUT/"comparison.lock.json",OUT/"scoring.lock.json"]
    save(LOCK,dict(utc=datetime.now(timezone.utc).isoformat(),hashes={str(f):digest(f) for f in files}))


def prepare():
    from quality_common import verify_stage
    check(load(LOCK)["hashes"])
    verify_stage("results")
    rows,items,actions,jobs=inputs()
    for x in jobs.values():
        x["prompt"]=prompt(x["opening"],x["extra"])
        x["prompt_hash"]=text_hash(x["prompt"])
    return rows,items,actions,jobs


def extract():
    from quality_common import lock
    _,_,_,jobs=prepare()
    target=CLAIMS/"decompositions.json"
    if target.exists():
        raise FileExistsError(target)
    raw=generate(jobs,CLAIMS/"batches")
    save(target,raw)
    lock("clean_extraction",[LOCK,target,*sorted((CLAIMS/"batches").glob("*.json"))])


def clean(jobs,raw):
    import re
    from verify_claims import parse
    def words(x):
        return re.findall(r"\w+", x.casefold())
    adjusted=[]
    removed={}
    for r in raw:
        job=jobs[r["key"]]
        claims=parse(r["text"],r["capped"])
        kept=[c for c in claims if words(c)!=words(job["opening"])]
        if len(kept)!=len(claims):
            removed[r["key"]]=[c for c in claims if c not in kept]
        adjusted.append(dict(r,text=json.dumps(kept)))
    return adjusted,removed


def candidates():
    from quality_common import verify_stage
    verify_stage("clean_extraction")
    rows,items,actions,jobs=prepare()
    raw,removed=clean(jobs,load(CLAIMS/"decompositions.json"))
    checks,hhem,lettuce=verification_inputs(jobs,raw,items)
    for k,r in checks.items():
        r["opening_echoes"]=removed.get(k,[])
    return rows,items,actions,checks,hhem,lettuce


def score(device):
    from quality_common import lock
    from quality_infer import isolated, cleanup
    import revision_claims as hh
    import revision_recheck as ld
    _,_,_,_,hhem,lettuce=candidates()
    if (OUT/"clean_scoring.lock.json").exists():
        raise FileExistsError("Already scored")
    with isolated(CLAIMS):
        if (CLAIMS/"hhem.lock.json").exists():
            scores=hh.get_cache("hhem")
        else:
            scores=hh.score_unique(hhem,{},"hhem",device)
        if scores.keys()!=hhem.keys():
            raise ValueError("Missing evidence scores")
        cleanup()
        ld.lettuce(lettuce,device)
    lock("clean_scoring",[OUT/"clean_extraction.lock.json",*sorted(CLAIMS.glob("*.json*"))])


def replay():
    from quality_common import verify_stage
    verify_stage("clean_scoring")
    rows,items,actions,checks,hhem,lettuce=candidates()
    raw=[]
    for method,refs in [("hhem",hhem),("lettuce",lettuce)]:
        check(load(CLAIMS/(method+".lock.json")))
        records=list(lines(CLAIMS/(method+".jsonl")))
        values={r["sha256"]:r for r in records}
        if len(records)!=len(values) or values.keys()!=refs.keys():
            raise ValueError("Claim score mismatch")
        raw.append(values)
    decisions=adjudge(checks,*raw)
    ledger=compare(rows,actions,decisions)
    coverage,counts,overlap=summarize(ledger,items,decisions)
    counts["unique_items"]=len(items)
    counts["distinct_hhem_inputs"]=len(hhem)
    counts["distinct_lettuce_inputs"]=len(lettuce)
    counts["opening_echoes_removed"]=sum(len(x["opening_echoes"]) for x in checks.values())
    counts["example_echoes"]=sum("river ice" in x["text"].lower()
                                 for x in load(CLAIMS/"decompositions.json"))
    return ledger,decisions,coverage,counts,overlap


def finish():
    from quality_common import guard, lock
    from quality_compare import csvfile
    if RESULT.exists():
        raise FileExistsError(RESULT)
    ledger,checks,coverage,counts,overlap=replay()
    with TemporaryDirectory(dir=OUT) as tmp:
        d=Path(tmp)
        save(d/"ledger.json",ledger)
        save(d/"checks.json",checks)
        save(d/"summary.json",counts)
        csvfile(d/"coverage.csv",coverage)
        csvfile(d/"overlap.csv",overlap)
        guard()
        d.rename(RESULT)
    lock("clean_results",[OUT/"clean_scoring.lock.json",*sorted(RESULT.iterdir())])
    print(counts["all"],counts["unique_items"])


if __name__=="__main__":
    activate()
    stage=sys.argv[1]
    if stage=="freeze":
        freeze()
    elif stage=="extract":
        extract()
    elif stage=="score":
        score(sys.argv[2] if len(sys.argv)>2 else "mps")
    elif stage=="finish":
        finish()
    else:
        raise ValueError(stage)
