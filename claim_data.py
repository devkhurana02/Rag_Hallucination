from confirm_adjudicate import reconcile
from confirm400 import ROOT,OUT,load,verify,checksum,Path
def dataset():
    verify(load(OUT/'evaluation/provenance.json'))
    labels,_,_=reconcile([OUT/f'confirm400-{s}.json' for s in 'AB'],OUT/'confirm400-resolved.json')
    src={r['id']:r for r in load(ROOT/'sources.json')}
    saved={(r['id'],r['model'],r['style']):r for f in ('responses','refusals') for r in load(OUT/'evaluation'/f'{f}.json')}
    records=[]
    for r in load(ROOT/'responses.json'):
        k=r['id'],r['model'],r['style']
        assert labels[k]['label']==saved[k]['label']
        records.append(dict(**r,**labels[k],question=src[k[0]]['question'],context=src[k[0]]['context']))
    return sorted(records,key=lambda r:(r['id'],r['model'],r['style']))
