"""Generate diagnostic claims, independently score them and replay the locked study."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

from verify_study import OUT, REPO, STUDY, activate
from hhem_predict import load, lines, digest, check, save
from verify_claims import candidate_jobs, verification_inputs, adjudge
from verify_policy import compare, summarize, key
from generate_shift import MODEL, REV

BASE = OUT / "comparison"
CLAIMS = OUT / "claims"
RESULT = OUT / "results"
FREEZE = OUT / "verification.lock.json"
BATCH, CAP = 4, 256


def freeze():
    from quality_common import guard
    guard()
    files = [STUDY, OUT/"protocol.md", *(REPO / (f + ".py") for f in
             ("verify_claims", "verify_policy", "verify_pipeline", "quality_review", "quality_human"))]
    save(FREEZE, dict(utc=datetime.now(timezone.utc).isoformat(), model=MODEL, revision=REV,
         temperature=0, thinking=False, seed=42, batch=BATCH, max_tokens=CAP,
         hashes={str(f): digest(f) for f in files}))
    print("Frozen verification rules", digest(FREEZE))


def inputs():
    from quality_common import guard, verify_stage
    guard()
    check(load(FREEZE)["hashes"])
    for stage in ("qwen", "mistral", "qwen_inference", "mistral_inference", "comparison"):
        verify_stage(stage)
    rows = load(BASE / "ledger.json")
    items = load(BASE / "items.json")
    actions = {key(r): r for g in ("qwen", "mistral") for r in load(OUT/g/"actions.json")}
    if len(actions) != len(rows) or set(actions) != set(map(key, rows)):
        raise ValueError("Misaligned base decisions")
    return rows, items, actions, candidate_jobs(rows, items, actions)


def extract():
    from quality_common import lock
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    from mlx_lm import load as load_model
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    _, _, _, jobs = inputs()
    folder = CLAIMS / "batches"
    folder.mkdir(parents=True, exist_ok=True)
    if (CLAIMS/"decompositions.json").exists():
        raise FileExistsError(CLAIMS)
    model, tok = load_model(snapshot_download(MODEL, revision=REV, local_files_only=True,
                             allow_patterns=["*.json","*.safetensors","*.jinja","*.txt","tokenizer.model"]))
    mx.random.seed(42)
    results = []
    for i in range(0,len(jobs),BATCH):
        keys = list(jobs)[i:i+BATCH]
        path = folder / f"{i:04}.json"
        if not path.exists():
            texts = [tok.apply_chat_template([dict(role="user", content=jobs[k]["prompt"])],
                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for k in keys]
            batch = batch_generate(model, tok, [tok.encode(t, add_special_tokens=False) for t in texts],
                     max_tokens=CAP, sampler=make_sampler(temp=0), return_token_ids=True)
            records = [dict(key=k, prompt_hash=jobs[k]["prompt_hash"], text=t,
                            capped=len(ids)>=CAP, tokens=len(ids)) for k,t,ids in
                            zip(keys,batch.texts,batch.token_ids,strict=True)]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, indent=2))
            tmp.replace(path)
            mx.clear_cache()
        records = load(path)
        if [r["key"] for r in records] != keys or any(
                jobs[r["key"]]["prompt_hash"] != r["prompt_hash"] for r in records):
            raise ValueError("Changed extraction batch")
        results.extend(records)
        print("Decomposed",len(results),"of",len(jobs),flush=True)
    save(CLAIMS/"decompositions.json",results)
    lock("extraction",[FREEZE, OUT/"comparison.lock.json", CLAIMS/"decompositions.json",
                       *sorted(folder.glob("*.json"))])


def read_claims():
    from quality_common import verify_stage
    verify_stage("extraction")
    rows, items, actions, jobs = inputs()
    tasks = verification_inputs(jobs, load(CLAIMS/"decompositions.json"), items)
    return rows, items, actions, tasks


def score(device):
    from quality_common import lock
    from quality_infer import isolated, cleanup
    import revision_claims as hh
    import revision_recheck as ld
    _, _, _, (_, hhem, lettuce) = read_claims()
    if (OUT/"scoring.lock.json").exists():
        raise FileExistsError("Already scored")
    with isolated(CLAIMS):
        if (CLAIMS/"hhem.lock.json").exists():
            scores = hh.get_cache("hhem")
        else:
            scores = hh.score_unique(hhem, {}, "hhem", device)
        if scores.keys() != hhem.keys():
            raise ValueError("Missing evidence scores")
        cleanup()
        ld.lettuce(lettuce, device)
    lock("scoring", [OUT/"extraction.lock.json", *sorted(CLAIMS.glob("*.json*"))])


def replay():
    from quality_common import verify_stage
    verify_stage("scoring")
    rows, items, actions, (jobs, hhem, lettuce) = read_claims()
    raw = []
    for method, refs in [("hhem", hhem), ("lettuce", lettuce)]:
        check(load(CLAIMS/(method+".lock.json")))
        records = list(lines(CLAIMS/(method+".jsonl")))
        values = {r["sha256"]: r for r in records}
        if len(records) != len(values) or values.keys() != refs.keys():
            raise ValueError("Claim score mismatch")
        raw.append(values)
    checks = adjudge(jobs, *raw)
    ledger = compare(rows, actions, checks)
    coverage, counts, overlap = summarize(ledger, items, checks)
    counts["unique_items"] = len(items)
    counts["distinct_hhem_inputs"] = len(hhem)
    counts["distinct_lettuce_inputs"] = len(lettuce)
    return ledger, checks, coverage, counts, overlap


def finish():
    from quality_common import guard, lock
    from quality_compare import csvfile
    if RESULT.exists():
        raise FileExistsError(RESULT)
    ledger, checks, coverage, counts, overlap = replay()
    with TemporaryDirectory(dir=OUT) as temp:
        d = Path(temp)
        save(d/"ledger.json",ledger)
        save(d/"checks.json",checks)
        save(d/"summary.json",counts)
        csvfile(d/"coverage.csv",coverage)
        csvfile(d/"overlap.csv",overlap)
        guard()
        d.rename(RESULT)
    lock("results",[OUT/"scoring.lock.json",*sorted(RESULT.iterdir())])
    print(counts["all"],counts["unique_items"])


if __name__ == "__main__":
    activate()
    stage = sys.argv[1]
    if stage == "freeze":
        freeze()
    elif stage == "extract":
        extract()
    elif stage == "score":
        score(sys.argv[2] if len(sys.argv)>2 else "mps")
    elif stage == "finish":
        finish()
    else:
        raise ValueError(stage)
