from claim_analysis import *
def check():
    d=dataset()
    for i,r in enumerate(d):r['index']=i
    pairs=[{r['model']:r for r in d if r['id']==key and r['style']=='detailed'} for key in sorted(set(r['id'] for r in d))]
    token='unable to answer based on given passages.'
    def mixed(r):return token in r['response'].lower()
    checks={}
    for name,sub in [('matched_words',[p for p in pairs if max(r['words'] for r in p.values())<=1.25*min(r['words'] for r in p.values())]),('both_in_range',[p for p in pairs if all(70<=r['words']<=100 for r in p.values())]),('no_boilerplate_or_cap',[p for p in pairs if not any(mixed(r) or r['at_limit'] for r in p.values())]),('all',pairs)]:
        for model in ['qwen','mistral']:
            rs=[p[model] for p in sub]
            bad=total=0
            for r in rs:
                for a,b in units(r['response'],True):
                    if r['response'][a:b].strip().lower()==token:continue
                    total+=1
                    bad+=int(any(s['start']<b and s['end']>a for s in r['spans']))
            checks[name+' '+model]=dict(n=len(rs),unsupported=sum(bool(r['spans']) for r in rs),bad_units=bad,units=total,mixed=sum(map(mixed,rs)),mixed_bad=sum(mixed(r) and bool(r['spans']) for r in rs))
    for model in ('qwen','mistral'):
        paired=[(s,p[model]) for p in pairs for s in d if s['id']==p[model]['id'] and s['style']=='short' and s['model']==model and s['label']=='Supported' and p[model]['spans']]
        checks['new '+model]=[len(paired),sum(min(z['start'] for z in r['spans'])>=next(units(r['response'],False))[1] for s,r in paired)]
    print(checks)
    (D/'checks.json').write_text(json.dumps(checks,indent=2))
    assert all(checksum(Path(p))==v for p,v in load(D/'original_hashes.json').items())
if __name__=='__main__':check()
