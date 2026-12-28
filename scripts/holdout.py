"""Fresh source groups. Run from the repository root with PYTHONPATH=src."""
from pathlib import Path
import csv, json, time, sys
from fit.model import adaptive
import numpy as np
from PIL import Image
from data import render
from labels import quality, RATES
from baselines import pilot, rate_index
from fit.model import load, balanced, fast, guided_search
from fit.codec import scaled, CONFIGS

def main():
    compare = "--adaptive" in sys.argv
    src=json.loads(Path('data/holdout.json').read_text())
    prev=json.loads(Path('data/sources.json').read_text())
    assert not {s['blob'] for s in src} & {s['blob'] for s in prev}
    params=json.loads(Path('models/baselines.json').read_text())
    y=np.array([json.loads(s)[-1] for s in Path('data/train.jsonl').read_text().splitlines()])
    table=[np.median(y[j::4,:,0],0) for j in range(4)]
    model=load('archive/v04/fit.npz')
    qmodel=load('archive/v04/quality.npz')
    def run(name, im, cap):
        if name=='adaptive':
            return adaptive(im,cap,model,qmodel)
        if name=='balanced':
            return balanced(im,cap,model,qmodel)
        if name=='guided':
            return fast(im,cap,model,qmodel,exact=True)
        r=rate_index(im,cap)
        if name=='pilot':
            order=params['pilot'][np.searchsorted(params['edges'],pilot(im,cap))]
        else:
            order=params['rate'][r] if name=='rate' else [0,2,4,6,8]
        for j in order:
            s,sub=CONFIGS[j]
            buf=guided_search(scaled(im,s),cap,sub,table[r][j],balanced=True)
            if buf:
                return buf
        raise ValueError('Infeasible cap')
    rng=np.random.default_rng(321)
    methods=['balanced','guided','pilot','rate','native']
    if compare:
        methods=['adaptive','balanced','pilot','rate','native']
    with open('results/adaptive.csv' if compare else 'results/holdout.csv','w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['key','group','kind','bpp','cap','method','bytes','ssim','psnr','ms'])
        for row in src:
            for page,im in render(row):
                im.thumbnail((960,960),Image.Resampling.LANCZOS)
                key=row['id']+'-'+str(page)
                group=row['repo'] if row['kind']=='screen' else row['id']
                if row['id'] in ('photo_new0_0','photo_new0_1'):
                    group='dog_pair'
                for rate in RATES:
                    cap=max(1250,round(rate*im.width*im.height/8))
                    times={name:[] for name in methods}
                    outputs={}
                    for rep in range(4):
                        for name in rng.permutation(methods):
                            start=time.perf_counter_ns()
                            b=run(name,im,cap)
                            t=(time.perf_counter_ns()-start)/1e6
                            assert 0<len(b)<=cap
                            if rep:
                                assert outputs[name]==b
                                times[name].append(t)
                            outputs[name]=b
                    for name,b in outputs.items():
                        out.writerow([key,group,row['kind'],rate,cap,name,len(b),
                                      *quality(im.tobytes(),im.size,b),np.median(times[name])])
                    f.flush()

if __name__=='__main__':
    main()
