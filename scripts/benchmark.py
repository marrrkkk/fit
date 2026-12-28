"""Measure every timed encoder on identical inputs. Score outputs outside timer."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,json,time
from pathlib import Path
import numpy as np
from labels import image,quality
from baselines import run
from fit.model import load, compress, fast, guided_search
from fit.codec import CONFIGS, scaled
from baselines import rate_index


def rule_fast(im,cap,params):
    # Same search without a network. Initialize from training medians by rate.
    r=rate_index(im,cap)
    for j in params['rate'][r]:
        s,sub=CONFIGS[j]
        b=guided_search(scaled(im,s),cap,sub,params['median'][r][j])
        if b:
            return b
    raise ValueError('No feasible JPEG found')


def benchmark(speed=False):
    params=json.loads(Path('models/baselines.json').read_text())
    model=load('models/fit.npz')
    rows=[json.loads(s) for s in Path('data/test.jsonl').read_text().splitlines()]
    quality_model=load('models/quality.npz')
    train=np.array([json.loads(s)[-1] for s in Path('data/train.jsonl').read_text().splitlines()])
    params['median']=[np.median(train[j::4,:,0],0) for j in range(4)]
    rng=np.random.default_rng(81)
    names=['native','fixed','rate','pilot','tradeoff','fit']
    if speed:
        names=['native','rate','fit','fast','rate_fast','pilot']
    with open('results/speed.csv' if speed else 'results/paired.csv','w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['key','kind','rate','cap','method','bytes','ssim','psnr','median_ms'])
        for key,view,rate,limit,labels in rows:
            im=image(key,view)
            raw=im.tobytes()
            times={k:[] for k in names}
            outputs={}
            for rep in range(4):
                for name in rng.permutation(names):
                    start=time.perf_counter_ns()
                    if name=='fast':
                        b=fast(im,limit,model,quality_model)
                    elif name=='rate_fast':
                        b=rule_fast(im,limit,params)
                    elif name=='fit':
                        b=compress(im,limit,model)
                    else:
                        b=run(name,im,limit,params)
                    ms=(time.perf_counter_ns()-start)/1e6
                    assert 0<len(b)<=limit
                    if rep:
                        assert outputs[name]==b
                        times[name].append(ms)
                    outputs[name]=b
            meta=[key,key.split('_')[0],rate,limit]
            for name in names:
                b=outputs[name]
                ss,ps=quality(raw,im.size,b)
                writer.writerow(meta+[name,len(b),ss,ps,np.median(times[name])])
            best=max(labels,key=lambda r:r[2])
            writer.writerow(meta+['oracle',*best[1:],''])
            file.flush()


if __name__=='__main__':
    import sys
    benchmark('--speed' in sys.argv)
