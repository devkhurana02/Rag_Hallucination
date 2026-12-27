"""Supplement the locked pilot with pooled counts and paired transfer diagnostics."""
import sys
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import f1_score
from verbosity_eval import (ARMS, CAL, DEST, POLICY, SEED, Path, digest, inputs,
                            integrity, load, reviews, summarize)


def main(a, b, resolved):
    hashes = {r["file"]: r["sha256"] for r in load(DEST / "provenance.json")}
    for path in [a, b, resolved, CAL, POLICY]:
        if hashes[path.name] != digest(path):
            raise ValueError(f"Different input {path}")
    rows = inputs()
    labels, _, pending = reviews([a, b], rows, resolved)
    assert not pending and all(v["label"] in {"Supported","Unsupported"} for v in labels.values())
    preds = integrity()
    cfg = load(CAL)["calibration"]
    cut = load(POLICY)["budgets"]["15"]["policy"]["upper"]
    arms = load(DEST / "metrics.json")["matched"]["arms"]
    ids = sorted({k[0] for k in rows})
    keys = [(i,*arm) for i in ids for arm in ARMS]
    y = np.array([labels[k]["label"] == "Unsupported" for k in keys])
    raw = np.array([preds[k]["predicted"] for k in keys], dtype=bool)
    scores = [sorted([t["prob"] for t,(s,e) in zip(preds[k]["tokens"], preds[k]["offsets"])
                      if e>s],reverse=True) for k in keys]
    def calibrate(name,x):
        return expit(cfg[name]["intercept"]+cfg[name]["coef"][0]*logit(np.clip(x,1e-6,1-1e-6)))
    p = calibrate("maximum",[s[0] for s in scores])
    q = calibrate("top3",[np.mean(s[:3]) for s in scores])
    keep = np.maximum(p,1-p)>=cut
    release = keep & (p<.5)
    errors = keep & ((p>=.5)!=y)
    lines = ["# Calibration and selective decisions", "",
             "Frozen Qwen fits applied to the adjudicated pilot. The observed and predicted columns refer to unsupported answers. Lower Brier scores indicate better probability predictions. F1 uses a 0.5 cutoff for calibrated scores.", "",
             "| Group | Observed | Mean max prediction | Mean top-3 prediction | Max Brier | Top-3 Brier | Native F1 | Max F1 | Top-3 F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    policy = ["", "## Transferred 15% policy", "",
              f"Flag at or above {cut:.2f} probability of unsupported content, release at or below {1-cut:.2f}, and abstain between those thresholds. Decision errors include both incorrect flags and unsupported releases.", "",
              "| Group | Decisions | Flags | Abstentions | Errors / decisions | Unsupported / released |",
              "|---|---:|---:|---:|---:|---:|"]
    groups = dict(zip(arms,[[0],[1],[2],[3]]))
    groups.update(Short=[0,2],Detailed=[1,3],Overall=list(range(4)))
    for name,idx in groups.items():
        m = np.isin(np.arange(len(y))%4,idx)
        briers = [np.mean((s[m]-y[m])**2) for s in (p,q)]
        f1s = [f1_score(y[m],z[m]) for z in (raw,p>=.5,q>=.5)]
        if name in arms:
            for key,v in zip(['maximum_brier','top3_brier','raw_f1','maximum_calibrated_f1','top3_calibrated_f1','risk_15','release_error_15'],
                             [*briers,*f1s,errors[m].sum()/keep[m].sum(),y[m & release].mean()]):
                assert np.isclose(v,arms[name]["metrics"][key]["estimate"])
        lines.append(f"| {name} | {y[m].mean():.1%} | {p[m].mean():.1%} | {q[m].mean():.1%} | " +
                     " | ".join(f"{v:.4f}" for v in [*briers,*f1s])+" |")
        policy.append(f"| {name} | {keep[m].sum()}/{m.sum()} | {(keep & ~release & m).sum()} | {(~keep & m).sum()} | {errors[m].sum()}/{keep[m].sum()} | {y[m & release].sum()}/{release[m].sum()} |")
    lines += policy + ["","## Pooled uncertainty","","Exploratory paired bootstrap using 2,000 draws of 32 questions with replacement. Each draw retains all four answers per question. Intervals condition on the frozen fits.",""]
    rng = np.random.default_rng(SEED)
    draws = np.vstack([np.arange(len(ids)),rng.integers(len(ids),size=(2000,len(ids)))])
    def total(x):
        return x.reshape(-1,4).sum(axis=1)[draws].sum(axis=1)
    for label,v in [('Decision error',total(errors)/total(keep)),('Unsupported fraction among releases',total(y&release)/total(release)),('Top-3 minus maximum Brier',total((q-y)**2-(p-y)**2)/len(y))]:
        s=summarize(v)
        lo,hi=s['ci95']
        lines.append(f"- {label} {v[0]:.4f} (95% interval {lo:.4f} to {hi:.4f})")
    lines += ["", "Detailed answers account for only four releases. Three were unsupported. The small denominator limits conclusions about future release risk. Mistral short has only one unsupported example, so a single changed flag substantially moves F1. See [paired results](report.md) for generator and prompt comparisons."]
    with (DEST/'transfer.md').open('x') as f:
        f.write('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
