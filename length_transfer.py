"""Compare frozen policies with paired resampling of whole questions."""
from length_aware import (Path, TemporaryDirectory, sys, np, expit, DEST, ARMS, LOCK,
                          FINAL, SEED, features, original, load, save, digest, reviews,
                          inputs, integrity, summarize, divide, rag)


def pilot(paths):
    hashes = {r['file']:r['sha256'] for r in load(DEST/'provenance.json')}
    for p in paths:
        if digest(p)!=hashes[p.name]:
            raise ValueError(p)
    data = inputs()
    labels,_,pending = reviews(paths[:2],data,paths[2])
    assert pending is None and len(labels)==128
    pred = integrity()
    assert all(r['label'] in ('Supported','Unsupported') for r in labels.values())
    return [dict(id=k[0],arm=' '.join(k[1:]),style=k[2],words=len(data[k]['response'].split()),
                 y=int(labels[k]['label']=='Unsupported'),score=pred[k]['score']) for k in sorted(data)]


def apply(rows,models):
    ans = {}
    for name,model in models.items():
        p = expit(features(rows,name=='length') @ model['coef'] + model['intercept'])
        for rule in ['global','bands','directional']+(['fixed'] if name=='length' else []):
            thresholds = []
            for r,v in zip(rows,p):
                group = 'short' if r['words']<=25 else 'long'
                if rule=='global':
                    group='all'
                action = ('flag' if v>=.5 else 'release') if rule=='directional' else 'symmetric'
                t = model['rules'][group][action]['threshold'] if rule!='fixed' else .69
                thresholds.append(2 if t is None else t)
            keep = np.maximum(p,1-p)>=thresholds
            ans[name+'_'+rule] = p,keep
    return ans


def metrics(y,p,keep,w):
    n = w.sum(1)
    flag = p>=.5
    release = keep & ~flag
    accepted = w@keep
    sent = w@release
    wrong = w@(keep & (flag!=y))
    bad = w@(release & y)
    bias = w@(p-y)/n
    return dict(brier=w@((p-y)**2)/n,bias=bias,absolute_bias=abs(bias),
                f1=divide(2*(w@(flag & y)),w@flag+w@y),
                coverage=accepted/n,risk=divide(wrong,accepted),
                release_rate=sent/n,release_error=divide(bad,sent),
                bad_release_per_attempt=bad/n),dict(decided=int(accepted[0]),errors=int(wrong[0]),
                                                     released=int(sent[0]),unsupported=int(bad[0]))


def assess(rows):
    models = load(LOCK)['models']
    predictions = apply(rows,models)
    ids,idx = np.unique([r['id'] for r in rows],return_inverse=True)
    n = len(ids)
    w = np.vstack([np.ones(n),np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,size=2000)])[:,idx]
    y = np.array([r['y'] for r in rows],bool)
    short = np.array([r['words']<=25 for r in rows])
    groups = {'all':np.ones(len(y),bool),'<=25 words':short,'>25 words':~short}
    if 'arm' in rows[0]:
        for field in ['style','arm']:
            for name in sorted({r[field] for r in rows}):
                groups[name]=np.array([r[field]==name for r in rows])
    result = {}
    for g,m in groups.items():
        weights = w[:,m]
        weights = weights[weights.sum(1)>0]
        result[g] = dict(n=int(m.sum()),positive=int(y[m].sum()),policies={})
        for name,(p,keep) in predictions.items():
            vals,counts = metrics(y[m],p[m],keep[m],weights)
            if name=='score_global':
                base=vals
            result[g]['policies'][name]=dict(**counts,mean_probability=float(p[m].mean()),
                metrics={k:summarize(v) for k,v in vals.items()},
                change={k:summarize(v-base[k]) for k,v in vals.items()})
    for i,r in enumerate(rows):
        r['predictions']={k:[float(p[i]),'abstain' if not keep[i] else 'flag' if p[i]>=.5 else 'release']
                          for k,(p,keep) in predictions.items()}
    return result


def run(path,*paths):
    lock=load(LOCK)
    assert original()==lock['hashes']
    dev=lock['development']
    test=rag(path,'evaluation')
    data=pilot(paths)
    assert len({r['id'] for r in dev+test+data})==88+136+32
    from evaluate_shift import INPUT, read
    sources=[r for r in read(INPUT) if r['role']=='calibration']
    for field in ['question','context']:
        clean=lambda s:' '.join(s.lower().split())
        assert not {clean(r[field]) for r in sources} & {clean(r[field]) for r in inputs().values()}
    results={}
    for group,rows in [('pilot',data),('ragtruth',test)]:
        results[group]=assess(rows)
        print(group,'above dev max',sum(r['words']>max(d['words'] for d in dev) for r in rows))
        for g,a in results[group].items():
            print(g,a['n'],a['positive'])
            for name,r in a['policies'].items():
                if name not in ('score_global','length_global','length_bands','length_fixed'):continue
                print(name,*[round(r['metrics'][k]['estimate'],4) for k in ['brier','bias','f1']],*[r[k] for k in ['errors','decided','unsupported','released']])
    for arm,a in load(DEST/'metrics.json')['matched']['arms'].items():
        for old,new in [('maximum_brier','brier'),('risk_15','risk'),('coverage_15','coverage'),('release_error_15','release_error')]:
            assert np.isclose(a['metrics'][old]['estimate'],results['pilot'][arm]['policies']['score_global']['metrics'][new]['estimate'])
    assert original()==lock['hashes'] and not FINAL.exists()
    with TemporaryDirectory(dir=FINAL.parent) as d:
        save(Path(d)/'metrics.json',results)
        save(Path(d)/'decisions.json',dict(pilot=data,ragtruth=test))
        save(Path(d)/'checksums.json',{str(p):digest(p) for p in [LOCK,Path(__file__),path,*paths]})
        Path(d).rename(FINAL)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
