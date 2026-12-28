"""Secondary test of exact quality search. Same interpolation for both sides."""
from fit.model import guided_search,load,fast
from fit.codec import scaled,CONFIGS
from baselines import pilot,rate_index
from labels import image,quality
from pathlib import Path
import numpy as np
import csv,time,json


def guided_rule(im,limit,params,table,name):
    rate=rate_index(im,limit)
    if name=='pilot':
        idx=np.searchsorted(params['edges'],pilot(im,limit))
        order=params['pilot'][idx]
    elif name=='native':
        order=[0,2,4,6,8]
    else:
        order=params['rate'][rate]
    for j in order:
        scale,sub=CONFIGS[j]
        buf=guided_search(scaled(im,scale),limit,sub,table[rate][j],exact=True)
        if buf:
            return buf
    raise ValueError('No feasible JPEG found')


if __name__=='__main__':
    p=json.loads(Path('models/baselines.json').read_text())
    model=load('models/fit.npz')
    quality_model=load('models/quality.npz')
    y=np.array([json.loads(s)[-1] for s in Path('data/train.jsonl').read_text().splitlines()])
    table=[np.median(y[j::4,:,0],0) for j in range(4)]
    rng=np.random.default_rng(998)
    names=['rate','native','pilot','guided']
    with open('results/guided.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['key','kind','rate','cap','method','bytes','ssim','psnr','median_ms'])
        for s in Path('data/test.jsonl').read_text().splitlines():
            key,v,rate,cap,_=json.loads(s)
            im=image(key,v)
            times={k:[] for k in names}
            outputs={}
            for rep in range(4):
                for name in rng.permutation(names):
                    start=time.perf_counter_ns()
                    if name=='guided':
                        b=fast(im,cap,model,quality_model,exact=True)
                    else:
                        b=guided_rule(im,cap,p,table,name)
                    t=(time.perf_counter_ns()-start)/1e6
                    assert b and len(b)<=cap
                    if rep:
                        times[name].append(t)
                        assert outputs[name]==b
                    outputs[name]=b
            for name,b in outputs.items():
                w.writerow([key,key.split('_')[0],rate,cap,name,len(b),
                            *quality(im.tobytes(),im.size,b),np.median(times[name])])
            f.flush()
