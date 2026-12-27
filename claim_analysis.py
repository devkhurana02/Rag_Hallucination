from claim_data import *
import csv,json,re,numpy as np
D=Path('reports/claims')
types={'F':'Factual detail','A':'Attribution or relation','E':'Cause, effect or purpose','Q':'Strength or interpretation'}
def units(t,clause):
    expr=r'(?<=[.!?])\s+(?=[A-Z0-9"“])'
    if clause: expr+=r'|;\s+|,\s+(?=(?:which|who|where|while|because|but|as|and|leading|making|resulting|allowing|providing|ensuring|suggesting|including|indicating)\b)|\s+(?=(?:because|whereas|although)\b)'
    start=0
    for m in re.finditer(expr,t):
        if re.search(r'(?:\b[A-Z]|\bMr|\bMrs|\bDr|\bSt|\bJr|\bProf|\bet al)\.$',t[:m.start()]):continue
        if t[start:m.start()].strip():yield start,m.start()
        start=m.end()
    if t[start:].strip():yield start,len(t)

def export(file,rows):
    with (D/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def analyze():
    originals={str(p):checksum(p) for folder in [OUT,ROOT,Path('reports/calibration400/development')] for p in folder.rglob('*') if p.is_file()}
    codes={int(i):v for i,v in (l.split() for l in (D/'codes.txt').read_text().splitlines())}
    answer=[];claims=[];errors=[]
    for i,r in enumerate(dataset()):
        if r['label']=='Refusal': continue
        text=r['response']
        base=dict(index=i,id=r['id'],model=r['model'],style=r['style'])
        marks=r['spans']
        assert len(marks)==len(codes.get(i,'')) and bool(marks)==(r['label']=='Unsupported')
        flagged=set()
        for s,c in zip(marks,codes.get(i,'')):
            flagged.update(range(s['start'],s['end']))
            errors.append(dict(**base,**s,category=types[c],question=r['question'],answer=text,evidence=r['context'],review_note=r['notes']))
        row=dict(**base,bad=int(bool(marks)),spans=len(marks),words=len(text.split()),cap=int(r['at_limit']),multi=int(len(marks)>1))
        for c in types:row[c]=int(c in codes.get(i,''))
        for name,clause in [('sent',False),('claim',True)]:
            hits=[]
            for j,(a,b) in enumerate(units(text,clause)):
                hit=any(k in flagged and not text[k].isspace() for k in range(a,b))
                hits.append(hit)
                if clause:claims.append(dict(**base,unit=j+1,start=a,end=b,overlap=int(hit),text=text[a:b],question=r['question']))
            assert any(hits)==bool(marks)
            row[name]=len(hits);row[name+'_bad']=sum(hits)
            row[name+'_first']=int(hits[0]);row[name+'_later_only']=int(any(hits) and not hits[0])
        answer.append(row)
    export('answers.csv',answer);export('claim_units.csv',claims);export('marked_spans.csv',errors)
    groups={}
    for m in ['qwen','mistral']:
        for s in ['short','detailed']:
            a=[r for r in answer if r['model']==m and r['style']==s]
            groups[m+' '+s]=dict(n=len(a),**{k:sum(r[k] for r in a) for k in list(a[0])[4:]})
    contrasts={}
    for condition in ['detailed','short','qwen','mistral']:
        field,other,levels=('model','style',['qwen','mistral']) if condition in ['short','detailed'] else ('style','model',['detailed','short'])
        sets=[{r['id']:r for r in answer if r[field]==v and r[other]==condition} for v in levels]
        ids=sorted(set(sets[0])&set(sets[1]))
        w=np.vstack([np.ones(len(ids)),np.random.default_rng(42).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000)])
        def val(side,k):return np.array([sets[side][i][k] for i in ids])
        def series(side,k,den):return (w@val(side,k))/(w@val(side,den) if den else len(ids))
        result=dict(n=len(ids),only_left=int(sum(val(0,'bad')>val(1,'bad'))),only_right=int(sum(val(0,'bad')<val(1,'bad'))),both=int(sum(val(0,'bad')*val(1,'bad'))))
        for k,den in [('bad',None),('claim_bad','claim'),('sent_bad','sent'),('sent_first',None),('sent_later_only',None),('spans','words')]+[(c,None) for c in types]:
            z=series(0,k,den)-series(1,k,den)
            result[k]=[float(z[0]),*np.quantile(z[1:],[.025,.975]).tolist()]
        contrasts[condition]=result
    print(len(errors),len(claims),len(originals))
    for k,v in groups.items():print(k,v)
    for k,v in contrasts.items():print(k,{a:np.round(b,3).tolist() for a,b in v.items()})
    assert all(checksum(Path(p))==v for p,v in originals.items())
    (D/'metrics.json').write_text(json.dumps(dict(groups=groups,contrasts=contrasts,categories=types),indent=2))
    (D/'original_hashes.json').write_text(json.dumps(originals,indent=2))
if __name__=='__main__':analyze()
