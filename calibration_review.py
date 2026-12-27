"""Package calibration400 and optionally check two independently exported reviews."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from calibration_sources import DEV, OUT, select, ROOT
from verbosity_package import package, save
from verify_packets import verify
from verbosity_review import decode, compare


def load(path):
    return json.loads(path.read_text())


def prepare():
    rows = load(DEV/'sources.json')
    for current,locked in zip(select(),rows,strict=True):
        assert current.keys()==locked.keys()
        for key,value in current.items():
            if key.endswith('_similarity'):
                assert abs(value-locked[key]) < 1e-10
            else:
                assert value==locked[key]
    assert not {r['id'] for r in rows} & {r['id'] for r in load(ROOT/'sources.json')}
    for name, size in [('qwen',4),('mistral',2)]:
        cfg = load(DEV/name/'config.json')
        assert cfg['batch_size']==size and cfg['seed']==42
        for i in range(0,200,size):
            batch = load(DEV/name/f'batch_{i:03}.json')
            assert len(batch)==size
            assert all(0<r['output_tokens']<=256 and r['at_limit']==(r['output_tokens']==256) for r in batch)
    OUT.mkdir(exist_ok=True)
    package(DEV,OUT,100,'calibration400')
    verify(DEV,OUT,100)
    paths=[DEV/f'{name}.json' for name in ('sources','responses','private_key')]
    paths+=[OUT/'generation_summary.json',OUT/'Reviewer_A.html',OUT/'Reviewer_B.html']
    save(OUT/'checksums.json',{str(p):sha256(p.read_bytes()).hexdigest() for p in paths})


def check(paths):
    for p,h in load(OUT/'checksums.json').items():
        if sha256(Path(p).read_bytes()).hexdigest()!=h:
            raise ValueError(f'Changed file {p}')
    keys=load(DEV/'private_key.json')
    answers={(r['id'],r['model'],r['style']):r['response'] for r in load(DEV/'responses.json')}
    reviews=[decode(load(path),slot,keys,answers) for path,slot in zip(paths,'AB',strict=True)]
    return compare(*reviews)


if __name__=='__main__':
    if len(sys.argv)==1:
        prepare()
    else:
        print(json.dumps(check(list(map(Path,sys.argv[1:]))),indent=2))
