"""Read-only replay from the private archive. Start in the parent of Rag_Hall."""
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

from hhem_predict import check, digest, load, lines

REPO = Path(__file__).resolve().parent
REPORT = Path("reports")
OPEN = REPORT / "opening"
QUALITY = REPORT / "quality/human-ea9ab185bf64"
CLAIM = REPORT / "claim_verify/human-fd0c230e55ef"
DEV = REPORT / "calibration400/development"
CONF = REPORT / "confirm400/evaluation"
ARMS = ("adaptive","verified","quality","first","ranked")


def table(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(left, right, message):
    require(json.loads(json.dumps(left, allow_nan=False)) == right, message)


def run(args, cwd=None):
    env = dict(os.environ, PYTHONPATH=str(REPO), HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    result = subprocess.run([sys.executable, "-B","-P",*map(str,args)], env=env, cwd=cwd,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def run_suite():
    code = """import unittest,sys
suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
r = unittest.TextTestRunner().run(suite)
print(r.testsRun,len(r.skipped))
sys.exit(not r.wasSuccessful() or bool(r.skipped))"""
    modules = {"tests."+p.stem for p in (REPO/"tests").glob("test_*.py")}
    repo_only = {"tests.test_live", "tests.test_evidence"}
    require(repo_only < modules, "Missing application tests")
    counts = {}
    for name, files, cwd in [("research", modules-repo_only, None),
                              ("application_and_aggregate", repo_only, REPO)]:
        answer = run(["-c", code, *sorted(files)], cwd)
        counts[name] = int(answer.strip().splitlines()[-1].split()[0])
    return counts


def baseline_and_shift():
    from metrics import summarize, counts, chars
    from hhem_cohorts import shift_rows, originals, detector_rows
    from evaluate_shift import evaluate, paired_intervals, fit
    result = load(REPORT/"test_metrics.json")
    raw = list(lines(REPORT/"test_predictions.jsonl"))
    equal(summarize(raw),result["response"],"Benchmark response metrics")
    tp=fp=fn=0
    for source,pred in zip(lines("data/test.jsonl"),raw,strict=True):
        require(source["id"]==pred["id"] and source["span_alignment"], "Misaligned spans")
        a,b = chars(source["labels"]), chars(pred["spans"])
        tp+=len(a & b)
        fp+=len(b - a)
        fn+=len(a - b)
    equal(counts(tp,fp,fn),result["character"],"Benchmark spans")
    archive = REPORT/"shift_final"
    expected = load(archive/"metrics.json")
    train = detector_rows(shift_rows(None,"calibration"),"lettuce")
    fresh = detector_rows(shift_rows(None,"evaluation"),"lettuce")
    _, old = originals(None, fresh)
    old = detector_rows(old,"lettuce")
    policy = load(archive/"policy.json")
    equal(fit(train,policy["budget"]),policy,"Shift fit")
    for k,rows in [("qwen",fresh),("original",old)]:
        equal(evaluate(rows,policy)[0],expected[k],k+" shift estimates")
    equal(paired_intervals(fresh,old,policy),expected["intervals"],"Shift interval mismatch")
    return {"baseline":len(raw),"matched_original":len(old),"qwen":len(fresh),
            "fit":len(train),"paired_draws":expected["bootstrap_repeats"]}


def calibration():
    from calibration400 import evaluate
    from confirm_evaluate import evaluate as confirm
    from hhem_cohorts import controlled
    # controlled() independently reconciles the two reviews and resolution and checks scores.
    pilot,dev,held = [controlled(None,s) for s in ("verbosity","calibration400","confirm400")]
    require(not {x["article"] for x in dev} & {x["article"] for x in held}, "Article overlap")
    metrics, models, _ = evaluate(load(DEV/"held_out.json"))
    equal(metrics,load(DEV/"metrics.json"),"Development estimates")
    equal(models,load("data/confirm400/frozen/models.json"),"Frozen fits")
    saved = load(CONF/"responses.json")
    data = [{k:v for k,v in row.items() if k!="predictions"} for row in saved]
    equal(confirm(data),load(CONF/"results.json"),"Confirmation metrics and primary interval")
    equal(data,saved,"Confirmation probabilities and actions")
    require(table(CONF/"comparison.csv")==table(REPO/"experiments/comparison.csv"),"Policy table")
    from experiments.summarize_archive import export
    equal(export(REPORT),load(REPO/"experiments/summary.json"),"Figure data")
    return dict(pilot=len(pilot),development=len(dev),confirmation=len(held),
                policy_rows=len(table(CONF/"comparison.csv")))


def revisions():
    import revision_human as rev
    check(load(rev.FINAL/"manifest.json"))
    items,links,labels,stats,_=rev.read_reviews()
    cohorts,data=rev.join()
    rows=cohorts["confirm400"]
    ids=rev.index_reviews(items,links,rows,data)
    records=rev.matched(rows,items,ids,labels["final"])
    equal(records,load(rev.FINAL/"matched_cases.json"),"Selective revision annotations")
    with TemporaryDirectory() as tmp:
        results=[rev.contrasts(records), *rev.policy_analysis(rows,ids,labels["final"])]
        names=["paired_differences","policies","subgroups","policy_intervals"]
        for name,result in zip(names,results,strict=True):
            p=Path(tmp)/(name+".csv")
            rev.table(p,result)
            require(table(p)==table(rev.FINAL/p.name),"Revision comparison "+name)
    for study,folder,module in [("quality",QUALITY,"quality_final"),("claim_verify",CLAIM,"verify_final")]:
        check(load(folder/"final/checksums.json"))
        # Each legacy study has different directory globals. Never share interpreters.
        stage = "from verify_study import activate; activate()" if study=="claim_verify" else ""
        code = f"""{stage}
from {module} import audit
from quality_compare import csvfile
from tempfile import TemporaryDirectory
from pathlib import Path
final=Path({str(folder/'final')!r})
results=audit(final)
with TemporaryDirectory() as tmp:
    for key,rows in results.items():
        p=Path(tmp)/(key+".csv")
        csvfile(p,rows)
        assert p.read_bytes()==(final/"supplement"/p.name).read_bytes(),key"""
        run(["-c",code])
    return dict(revision=len(items),quality=load(QUALITY/"agreement.json")["items"],
                corrected_verification=load(CLAIM/"agreement.json")["items"])


def opening():
    # A new interpreter makes path binding explicit, including for the full replay.
    run(["-c", """from opening_study import activate,ROOT,OUT
activate()
from quality_common import guard,verify_stage,load
from opening_sources import sample
from quality_compare import assemble
from opening_pipeline import BASE
guard()
for s in ('qwen','mistral','qwen_inference','mistral_inference','comparison',
          'extraction','scores','results','review'):
    verify_stage(s)
assert sample()[0]==load(ROOT/'sources.json')
ledger,items=assemble()
assert ledger==load(BASE/'ledger.json') and items==load(BASE/'items.json')"""])
    # Only run the existing report in verify mode after checking every target already exists.
    for name in ("coverage.csv","overlap.csv","summary.json","report.md"):
        left = OPEN/"results"/name
        right = REPO/"experiments/opening"/("README.md" if name=="report.md" else name)
        require(left.read_bytes()==right.read_bytes(),"Opening aggregate mismatch")
    run([REPO/"opening_report.py"])
    rows=load(OPEN/"results/ledger.json")
    items=load(OPEN/"results/items.json")
    stats=load(OPEN/"review/audit.json")
    require({h for r in rows for h in (r["opening_id"],*r["outputs"].values())} == set(items),
            "Review universe incomplete")
    require(len(rows)==200 and len(items)==stats["records"]==453, "Review cohort size")
    counts={}
    for g in ("qwen","mistral"):
        per_arm={m:sum(bool(r["decisions"][m]) for r in rows if r["model"]==g) for m in ARMS}
        require(len(set(per_arm.values()))==1,"Unequal release quota")
        counts[g]=per_arm["adaptive"]
    return dict(questions=stats["questions"],drafts=len(rows),review_items=len(items),matched=counts)


def audit():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Replay requires Python assertions")
    old=load(OPEN/"prior.json")
    current=load(OPEN/"completed_checksums.json")
    check(old)
    check(current)
    audit_data=dict(python=platform.python_version(), prior_files=len(old),opening_files=len(current))
    for name,task in [("benchmark_shift",baseline_and_shift),("calibration",calibration),
                      ("revisions",revisions),("opening",opening),("tests",run_suite)]:
        audit_data[name]=task()
        print(name, audit_data[name], flush=True)
    audit_data["independent_detector"]=run([REPO/"hhem_audit.py"]).strip()
    check(old)
    check(current)
    return audit_data


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
