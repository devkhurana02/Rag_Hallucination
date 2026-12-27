"""Development and evaluation are separate commands. Run from project root."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from evaluate_shift import GRID, choose, labeled, INPUT, OUTPUT, read, digest
from verbosity_eval import (DEST, POLICY, ARMS, ROOT, load, save, integrity, inputs,
                            reviews, summarize, divide)

OUT = Path('reports/length_aware')
LOCK = OUT/'development.json'
FINAL = OUT/'evaluation'
BUDGET = .15
SEED = 42


def original():
    paths = [p for d in [DEST, Path('reports/shift_final'), Path('reports/length_study'),
                         Path('reports/exploratory'), ROOT/'detector']
             for p in d.rglob('*') if p.is_file()]
    paths += [INPUT, OUTPUT, ROOT/'responses.json', ROOT/'sources.json',
              Path('reports/shift_manifest.json'),Path(__file__)]
    return {str(p):digest(p) for p in sorted(paths)}


def rag(path, role):
    prov = load(Path('reports/shift_final/provenance.json'))
    if digest(path)!=prov['grounding-review-completed.json'] or digest(OUTPUT)!=prov[OUTPUT.name]:
        raise ValueError('Changed RAGTruth data')
    data = {r['source_id']:r for r in read(INPUT)}
    if digest(INPUT)!=prov[INPUT.name]:
        raise ValueError('Changed generations')
    labels = {r['source_id']:r for r in load(path)['records']}
    items = labeled(role,labels)[0]
    split = 'train' if role=='calibration' else 'test'
    assert len(items)==len({r['source_id'] for r in items})==(88 if split=='train' else 136)
    assert all(data[r['source_id']]['split']==split for r in items)
    return [dict(id=r['source_id'],words=len(data[r['source_id']]['response'].split()),
                 score=r['score'],y=r['target']) for r in items]


def features(records, length):
    x = logit(np.clip([r['score'] for r in records],1e-6,1-1e-6))
    return np.column_stack([x,np.log([r['words'] for r in records])]) if length else x[:,None]


def directional(y,p,flag):
    for t in GRID:
        mask = ((p>=.5)==flag) & (np.maximum(p,1-p)>=t)
        n = int(mask.sum())
        errors = int((y[mask]!=flag).sum())
        if n>=10 and errors/n<=BUDGET:
            return dict(threshold=float(t),accepted=n,errors=errors)
    return dict(threshold=None,accepted=0,errors=0)


def develop(path):
    rows = rag(path,'calibration')
    y = np.array([r['y'] for r in rows])
    short = np.array([r['words']<=25 for r in rows])
    lock = dict(hashes=original(),development=rows,budget=BUDGET,seed=SEED,models={})
    for name in ['score','length']:
        x = features(rows,name=='length')
        p = np.empty(len(rows))
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=SEED).split(x,y):
            p[va] = LogisticRegression().fit(x[tr],y[tr]).predict_proba(x[va])[:,1]
        fit = LogisticRegression().fit(x,y)
        rules = {}
        for group,m in [('all',np.ones(len(y),bool)),('short',short),('long',~short)]:
            rules[group] = dict(n=int(m.sum()),positives=int(y[m].sum()),
                                symmetric=choose(y[m],p[m],BUDGET),
                                release=directional(y[m],p[m],False),
                                flag=directional(y[m],p[m],True))
        lock['models'][name] = dict(coef=fit.coef_[0].tolist(),intercept=float(fit.intercept_[0]),
                                    oof=p.tolist(),rules=rules)
        print(name,fit.coef_,rules)
    old = load(POLICY)['budgets']['15']['policy']
    base = lock['models']['score']
    assert np.allclose([old['slope'],old['intercept']],[*base['coef'],base['intercept']])
    assert base['rules']['all']['symmetric']==old['oof_policy']
    OUT.mkdir(exist_ok=False)
    save(LOCK,lock)


if __name__=='__main__' and sys.argv[1]=='fit':
    develop(Path(sys.argv[2]))
