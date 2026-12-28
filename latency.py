"""Time whole in-memory compression, and check runs against recorded decisions."""
import csv
import time
from pathlib import Path
import numpy as np
from train import rule,json
from generate import source
from core import SCALES, fit, features, descriptors, load, compress, predict


def baseline(im,cap,name,p):
    if name=='fixed':
        k=p[0]
    else:
        if name=='contrast':
            x=np.r_[np.zeros(4),descriptors(im,cap)]
        else:
            x=features(im,cap,name)
        if name=='pilot':
            q=np.ones((1,len(SCALES)))
        else:
            candidates=[fit(im,s,cap) for s in SCALES]
            q=np.array([[v[0] for v in candidates]])
        k=rule(x[None,:],q,name,p)[0]
        if name!='pilot':
            return candidates[k][1]
    for s in SCALES[k:]:
        b=fit(im,s,cap)[1]
        if b is not None:
            return b
    raise ValueError('No feasible setting found')


def measure():
    params=json.loads(Path('rules.json').read_text())
    names=['fixed','pilot','tradeoff','contrast','fit1']
    if params['winner'] not in names:
        names.append(params['winner'])
    model=load()
    rng=np.random.default_rng(345)
    with open('test.csv') as f:
        test=list(csv.DictReader(f))
    subset=rng.choice(len(test),180,replace=False)
    ims=[source(int(test[i]['id']))[0] for i in subset]
    descriptors_list=[descriptors(im,int(test[i]['budget'])) for im,i in zip(ims,subset)]
    ts={name:[] for name in names}
    for rep in range(4):
        for im,i in zip(ims,subset):
            cap=int(test[i]['budget'])
            for name in rng.permutation(names):
                t=time.perf_counter_ns()
                if name=='fit1':
                    b=compress(im,cap,model)
                else:
                    b=baseline(im,cap,name,params[name])
                elapsed=(time.perf_counter_ns()-t)/1e6
                assert b and len(b)==int(test[i][name+'_bytes'])<=cap
                if rep:
                    ts[name].append(elapsed)
    for name,v in ts.items():
        print(name,'ms p50/p95',np.percentile(v,[50,95]))
    t=time.perf_counter()
    for _ in range(100):
        for x in descriptors_list:
            predict(x,model)
    print('network mean us',(time.perf_counter()-t)*1e6/(100*len(subset)))


if __name__=='__main__':
    measure()
