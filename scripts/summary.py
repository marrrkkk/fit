import csv,json
from pathlib import Path
import numpy as np

sources={r['id']:r for r in json.loads(Path('data/sources.json').read_text())}
def cluster(key):
    i=key.split('-')[0]
    return sources[i]['repo'] if i.startswith('screen') else i


def summary(file,model):
    with open('results/'+file+'.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==188*(4 if file=='guided' else 7)
    assert all(0<int(r['bytes'])<=int(r['cap']) for r in rows)
    rng=np.random.default_rng(512)
    print(file)
    for kind in ['all','photo','screen','doc']:
        subset=[r for r in rows if kind=='all' or r['kind']==kind]
        methods=list(dict.fromkeys(r['method'] for r in subset))
        groups=[cluster(r['key']) for r in subset if r['method']==model]
        keys=np.unique(groups)
        counts=np.array([groups.count(k) for k in keys])
        weights=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=5000)
        print(kind,len(groups)//4,'images',len(keys),'groups')
        def values(name,field):
            return np.array([float(r[field] or 'nan') for r in subset if r['method']==name])
        for name in methods:
            scores=values(name,'ssim')
            d=values(model,'ssim')-scores
            totals=np.array([d[np.array(groups)==k].sum() for k in keys])
            lo,hi=np.percentile((weights@totals)/(weights@counts),[2.5,97.5])
            t=values(name,'median_ms')
            print('%-10s %.5f %.3f %.3f %.3f  delta %.5f [%.5f, %.5f]'%
                (name,scores.mean(),values(name,'psnr').mean(),np.median(t),np.percentile(t,95),d.mean(),lo,hi))


if __name__=='__main__':
    print('method RGB-block-SSIM PSNR-dB median-ms p95-ms  model minus row SSIM, source bootstrap')
    summary('paired','fit')
    summary('speed','fast')
    summary('guided','guided')
    with open('results/repeat.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==188
    print('Repeat median times in ms')
    for name in ('guided_ms','pilot_ms'):
        print(name,np.median([float(r[name]) for r in rows]))
    print('Faster cases',sum(float(r['guided_ms'])<float(r['pilot_ms']) for r in rows))
